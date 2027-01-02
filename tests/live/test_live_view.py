# Architect: Hans Bihs
"""The 3D view as a person uses it: what the wheel, the drags, a pinch and the keys
do to the camera and to what is seen. Each test is a behaviour agreed on, most of
them after a change elsewhere broke it (the commit named in the test).

A real 3D view is needed (conftest.py); ``tools/check_live_view.sh`` runs these.
"""

import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt
from reef3d_fixtures import make_run

from lagoonviz.render.scene3d import VIEWS


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ======================================================================== framing
def test_frame_all_shows_the_scene(live):
    """Frame all: the scene fills a good part of the view, all of it in view."""
    assert live.seen() > 0.15
    low, high = live.view.bounds()
    corners = [
        (x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])
    ]
    w, h = live.size
    for corner in corners:
        x, y = live.where_on_screen(corner)
        assert -1 <= x <= w + 1 and -1 <= y <= h + 1, corner


# ======================================================================== the wheel
def test_the_wheel_zooms_into_the_middle_without_turning(live):
    """0140: zooming towards the cursor slid the scene sideways. The wheel zooms
    into the middle of the view: the view does not turn, and what is in the
    middle stays in the middle, nearer."""
    forward, before = live.forward, live.surface_at()
    distance = np.linalg.norm(before - live.position)
    live.zoom(10, where=live.at(0.8, 0.3))  # the cursor off the middle
    np.testing.assert_allclose(live.forward, forward, atol=1e-6)
    np.testing.assert_allclose(live.where_on_screen(before), live.middle, atol=3.0)
    assert np.linalg.norm(before - live.position) < 0.5 * distance


def test_zooming_in_gets_as_close_as_wanted(live):
    """0138, 0140: the zoom stopped short (the near clip plane at a hundredth of the
    whole scene; zooming about the middle of the model, never past it). Zoomed in
    far, the surface in the middle is still there, very near."""
    before = live.surface_at()
    distance = np.linalg.norm(before - live.position)
    live.zoom(60)
    assert live.surface_at() is not None
    assert np.linalg.norm(live.surface_at() - live.position) < 0.01 * distance
    assert live.camera.near < np.linalg.norm(live.surface_at() - live.position)


def test_zooming_out_again_comes_back(live):
    position = live.position
    live.zoom(15)
    live.zoom(-15)
    assert live.seen() > 0.15
    assert np.linalg.norm(live.position - position) < 0.2 * np.linalg.norm(position)


def test_frame_all_after_turning_then_zooming_keeps_the_view(live):
    """0141: after Frame all, the wheel put the camera's orientation from before
    back: the view turned and the scene was gone."""
    live.drag(live.at(0.3, 0.5), live.at(0.7, 0.4))  # turned
    live.viewport.frame("perspective")
    live.settle()
    framed = live.forward
    live.zoom(5)
    np.testing.assert_allclose(live.forward, framed, atol=1e-6)
    assert live.seen() > 0.15


def test_a_pinch_zooms(live):
    """0140: a trackpad pinch did nothing (rendercanvas does not pass it on)."""
    distance = np.linalg.norm(live.surface_at() - live.position)
    live.pinch(0.5)
    assert np.linalg.norm(live.surface_at() - live.position) < 0.8 * distance


# ======================================================================== drags
def test_a_left_drag_turns_about_the_middle(live):
    """0140: the view turned about the middle of the whole model, swinging what it
    looks at away. A drag turns it about the surface in the middle of the view."""
    live.zoom(8)
    middle = live.surface_at()
    forward = live.forward
    live.drag(live.at(0.4, 0.5), live.at(0.6, 0.5))
    assert not np.allclose(live.forward, forward, atol=1e-3)  # turned
    np.testing.assert_allclose(live.where_on_screen(middle), live.middle, atol=4.0)


def test_a_right_drag_moves_without_turning(live):
    forward, position = live.forward, live.position
    live.drag(live.at(0.4, 0.5), live.at(0.6, 0.5), button=Qt.RightButton)
    np.testing.assert_allclose(live.forward, forward, atol=1e-6)
    assert np.linalg.norm(live.position - position) > 1e-3


def test_cmd_drag_moves_too(live):
    forward, position = live.forward, live.position
    live.drag(live.at(0.4, 0.5), live.at(0.6, 0.6), modifiers=Qt.ControlModifier)
    np.testing.assert_allclose(live.forward, forward, atol=1e-6)
    assert np.linalg.norm(live.position - position) > 1e-3


def test_frame_all_is_not_undone_by_a_drag_easing_out(live):
    """0141: a drag still easing out (pygfx damps it) undid Frame all."""
    live.drag(live.at(0.2, 0.5), live.at(0.8, 0.5), steps=2, flick=True)  # it coasts
    assert live.viewport.controller._actions  # (still easing out)
    live.viewport.frame("perspective")
    framed = live.forward
    for _ in range(10):
        live.settle()
    np.testing.assert_allclose(live.forward, framed, atol=1e-6)


# ======================================================================== keys
@pytest.mark.parametrize(
    ("key", "modifiers", "view"),
    [
        (Qt.Key_1, Qt.NoModifier, "front"),
        (Qt.Key_3, Qt.NoModifier, "right"),
        (Qt.Key_7, Qt.NoModifier, "top"),
        (Qt.Key_1, Qt.ControlModifier, "back"),
        (Qt.Key_1, Qt.MetaModifier, "back"),  # (a Mac's Ctrl key)
        (Qt.Key_3, Qt.ControlModifier, "left"),
    ],
)
def test_keys_for_the_named_views(live, key, modifiers, view):
    live.canvas.setFocus()
    live.key(key, modifiers)
    np.testing.assert_allclose(live.forward, _unit(VIEWS[view][0]), atol=1e-6)
    assert live.seen(grid=15) > 0  # (from a side the flat surfaces are seen edge-on)


def test_home_frames_and_5_toggles_orthographic(live):
    live.canvas.setFocus()
    live.zoom(20)
    live.key(Qt.Key_Home)
    assert live.seen() > 0.15
    live.key(Qt.Key_5)
    assert float(live.camera.fov) == 0
    live.key(Qt.Key_5)
    assert float(live.camera.fov) > 0


def test_arrow_keys_move_and_cmd_arrows_step_the_time(live):
    """0139: with the view in focus, Cmd + arrow moved the view a tenth of it
    instead of stepping an output."""
    live.canvas.setFocus()
    timeline = live.window.timeline
    first = timeline.frame_of(live.window.session.scene.time)
    position = live.position
    live.key(Qt.Key_Right)
    assert np.linalg.norm(live.position - position) > 1e-3
    assert timeline.frame_of(live.window.session.scene.time) == first
    live.key(Qt.Key_Right, Qt.ControlModifier)
    assert timeline.frame_of(live.window.session.scene.time) == first + 1
    position = live.position
    live.key(Qt.Key_Left, Qt.ControlModifier)
    assert timeline.frame_of(live.window.session.scene.time) == first
    np.testing.assert_allclose(live.position, position)


# ======================================================================== 2D
def test_2d_drags_move_and_the_wheel_zooms(live):
    live.canvas.setFocus()
    live.key(Qt.Key_2)
    assert live.viewport.two_d
    forward = live.forward
    live.drag(live.at(0.4, 0.5), live.at(0.6, 0.5))  # a left drag: moves, no turn
    np.testing.assert_allclose(live.forward, forward, atol=1e-6)
    width = float(live.camera.width)
    live.zoom(5)
    assert float(live.camera.width) < 0.8 * width
    live.key(Qt.Key_2)
    assert not live.viewport.two_d


# ======================================================================== probe
def test_probe_lists_the_values_where_clicked(live):
    live.canvas.setFocus()
    live.key(Qt.Key_P)
    assert live.viewport.probing
    live.click(live.middle)
    assert live.viewport._probe_at is not None
    live.key(Qt.Key_Escape)
    assert not live.viewport.probing


# ======================================================================== session
def test_a_session_brings_its_view_back(live, tmp_path):
    live.zoom(6)
    live.drag(live.at(0.4, 0.5), live.at(0.55, 0.45))
    live.settle()
    forward, position = live.forward, live.position
    path = tmp_path / "view.lagoon-session"
    live.viewport._store_camera()
    assert live.window.save_session_to(path)
    live.viewport.frame("top")
    live.window.open_session(path)
    live.wait_for_data()
    np.testing.assert_allclose(live.forward, forward, atol=1e-5)
    np.testing.assert_allclose(live.position, position, atol=1e-4 * np.linalg.norm(position))
    assert live.seen() > 0.05
    live.zoom(3)  # and zooming on from there keeps it
    np.testing.assert_allclose(live.forward, forward, atol=1e-5)


# ======================================================================== looks
def test_the_sea_look_in_the_window(live):
    """The Sea look (22 Dec 2026): on from the menu, the water picked as before, its
    ripples moving with the time, 2D and back, and off again without a trace."""
    before = live.surface_at()
    live.window.look_actions["sea"].trigger()
    live.wait_for_data()
    assert live.view._shown["free_surface-1"].display.values is None  # natural water
    assert live.view.sea and "free_surface-1" in live.view._around
    np.testing.assert_allclose(live.surface_at(), before, atol=1e-2 * np.linalg.norm(before))
    time = live.view._water_time
    live.key(Qt.Key_Right, Qt.ControlModifier)
    live.wait_for_data()
    assert live.view._water_time[0] > time[0]
    live.canvas.setFocus()
    live.key(Qt.Key_2)
    live.wait_for_data()
    assert not live.view._around  # a drawing: no sea around it
    live.key(Qt.Key_2)
    live.wait_for_data()
    assert "free_surface-1" in live.view._around
    live.window.look_actions["studio"].trigger()
    live.wait_for_data()
    assert not live.view._around and not live.view._seas()
    assert live.view._shown["free_surface-1"].display.values is not None


def test_the_weather_in_the_window(live):
    """The Sea look's sky: the light and what the water mirrors follow it at once."""
    live.window.look_actions["sea"].trigger()
    live.wait_for_data()
    sun, sky = live.view.sun.intensity, live.view._seas()[0][1].mesh.material.surroundings
    live.window.session.set_sky("overcast")
    live.settle()
    assert live.view.sun.intensity < 0.1 * sun
    assert live.view._seas()[0][1].mesh.material.surroundings is not sky
    live.window.look_actions["studio"].trigger()
    live.wait_for_data()
    assert live.view.sun.intensity == pytest.approx(2.4)  # the engineering looks have no weather


def test_the_time_of_day_in_the_window(live, qtbot):
    """View > Sun and sky > Time of day: a clock that goes on with the run takes the light and
    the sky along, from day to night."""
    live.window.look_actions["sea"].trigger()
    live.settle()
    session, view = live.window.session, live.view
    session.set_time(0.0)
    session.set_time_of_day(12.0, (3, 20), until=24.0)
    live.settle()
    end = session.data.time_range()[1]
    assert end > 0
    noon, day = view.sun.intensity, view._sky_made[1]
    assert view.sky_sun[2] > 0.4
    session.set_time(end)
    assert view.sky_sun[2] < 0 < view.sun_direction[2]  # the light at once: the moon's
    assert view.sun.intensity < 0.2 * noon
    coarse = view._sky_made[1]
    assert coarse is not day and coarse.size[0] == view.preset.sky_size // 4
    qtbot.waitUntil(lambda: view._sky_made[1].size[0] == view.preset.sky_size, timeout=60000)
    live.settle()
    session.set_time_of_day(None)
    session.set_time(0.0)
    live.settle()
    assert view.sun_override is None and view.sun.intensity == pytest.approx(noon, rel=0.6)


def test_the_sea_looks_settings_in_the_window(live):
    """View > Sea look: the open window's boxes and slider change the 3D view at once."""
    live.window.look_actions["sea"].trigger()
    live.wait_for_data()
    dialog = live.window.show_sea_dialog()
    live.settle()

    def slope():
        material = live.view._seas()[0][1].mesh.material
        return float(material.uniform_buffer.data["ripple_slope"])

    before = slope()
    assert before > 0 and live.view._around
    dialog.boxes["ocean"].click()
    dialog.amounts["ripples"].setValue(50)
    live.settle()
    assert not live.view._around and slope() == pytest.approx(0.5 * before, rel=1e-4)
    dialog.own.click()
    live.settle()
    assert "free_surface-1" in live.view._around and slope() == pytest.approx(before)
    dialog.close()
    live.window.look_actions["studio"].trigger()
    live.wait_for_data()


def test_the_wave_basin_look_in_the_window(live):
    """The hall comes with the look and goes with it, and the water plays in it."""
    live.window.look_actions["wave_basin"].trigger()
    live.wait_for_data()
    live.settle()
    scenery = live.view.scenery
    assert {"hall", "hall floor", "hall things"} <= set(scenery._drawn)
    assert live.view._hall is not None and "free_surface-1" not in live.view._around
    live.window.session.set_time(1.0)
    live.wait_for_data()
    live.window.look_actions["sea"].trigger()
    live.wait_for_data()
    live.settle()
    assert not scenery._drawn and "free_surface-1" in live.view._around
    live.window.look_actions["studio"].trigger()
    live.wait_for_data()


def test_the_wave_basin_is_drawn_coarser_only_while_it_moves(live, qtbot):
    """On a graphics card that cannot keep up: fewer pixels while the view is turned, all of
    them once it stands still, and none fewer in the other looks."""
    panel = live.window.viewport
    live.window.look_actions["wave_basin"].trigger()
    live.wait_for_data()
    live.settle()
    full = panel.renderer.pixel_scale
    scales = []
    draw = panel.view.render
    panel.view.render = lambda renderer: (scales.append(renderer.pixel_scale), draw(renderer))
    try:
        panel.sharpness.step = 2
        live.drag(live.at(0.4, 0.5), live.at(0.6, 0.5))
        assert min(scales) == 0.5 * full
        qtbot.waitUntil(lambda: panel._sharp and scales[-1] == full, timeout=60_000)
        assert panel.canvas_snapshot() is not None and scales[-1] == full
        live.window.look_actions["studio"].trigger()
        live.settle()
        scales.clear()
        live.drag(live.at(0.4, 0.5), live.at(0.6, 0.5))
        assert set(scales) == {full}
    finally:
        panel.view.render = draw


def test_the_harbour_look_in_the_window(live, qtbot, tmp_path):
    """The Harbour look: its surroundings come from a thread while the window goes on, a
    quay is clicked in the 2D view, and off again without a trace."""
    from harbour_case import make

    live.window.open_case(make(tmp_path / "harbour"))
    live.wait_for_data()
    live.window.look_actions["harbour"].trigger()
    live.wait_for_data()
    dialog = live.window.show_sea_dialog()
    dialog.ships.setCurrentIndex(dialog.ships.findData("container ship"))
    qtbot.waitUntil(
        lambda: (
            {"land", "trees"} <= set(live.view.scenery._drawn) and bool(live.view.scenery.hides)
        ),
        timeout=60000,
    )
    assert not live.view.scenery.waits
    # the ship is under way: her waves come from the thread too, and lamps after sunset
    session = live.window.session
    session.set_time(1.0)
    live.wait_for_data()
    assert len(live.view._under_way) == 1
    qtbot.waitUntil(lambda: bool(live.view._water._wakes), timeout=60000)
    session.set_sky("night")
    qtbot.waitUntil(lambda: live.view.scenery.lit == 1.0, timeout=60000)
    session.set_sky(None)
    session.set_sea_look(real=True)  # no georeference here: the window says so
    qtbot.waitUntil(lambda: "georeference" in dialog.report.text(), timeout=60000)
    session.set_sea_look(real=False)
    dialog.boxes["trees"].click()  # (their thousands take long without a graphics card)
    dialog.sliders["mountains"].setValue(800)  # made in the thread, too, then drawn
    qtbot.waitUntil(lambda: live.view.scenery.alpine[0] > 0, timeout=60000)
    qtbot.waitUntil(lambda: len(live.view.scenery.shown("land").children) == 2, timeout=60000)
    dialog.sliders["mountains"].setValue(0)
    qtbot.waitUntil(lambda: live.view.scenery.alpine[0] == 0, timeout=60000)
    qtbot.waitUntil(lambda: len(live.view.scenery.shown("land").children) == 1, timeout=60000)
    dialog.draw.click()
    assert live.viewport.two_d
    live.settle()
    for at in ((0.4, 0.4), (0.6, 0.4), (0.6, 0.4)):  # the last point again: the end
        live.click(live.at(*at))
    assert len(live.window.session.scene.quays) == 1 and not live.viewport.two_d
    qtbot.waitUntil(lambda: "quays" in live.view.scenery._drawn, timeout=60000)
    dialog.close()
    live.window.look_actions["studio"].trigger()
    live.wait_for_data()
    assert not live.view.scenery.group.visible and not live.view.scenery.hides


def test_a_setting_changed_while_the_white_water_is_made_is_not_lost(live, tmp_path):
    """It showed the foam of the setting before, until something else changed."""
    live.window.new_session()
    live.window.open_case(make_run(tmp_path / "timed", frames=8, print_interval=0.5))
    live.wait_for_data()
    live.window.look_actions["sea"].trigger()
    live.wait_for_data()
    live.wait_for_foam()
    port, session = live.window.viewport, live.window.session
    for life in (0.7, 0.4, 0.0):  # (as a slider is dragged)
        session.set_sea_look(foam_life=life)
        assert port._foam_busy
    live.wait_for_foam()
    assert port._foam_layer.lasting == 0.0
    assert port._foam_wanted[1][5] == 0.0


def test_white_water_is_made_ahead_while_playing(live, tmp_path):
    """The next output's is there with its waves: nothing waits for it."""
    live.window.new_session()
    live.window.open_case(make_run(tmp_path / "timed", frames=8, print_interval=0.5))
    live.wait_for_data()
    live.window.look_actions["sea"].trigger()
    live.wait_for_data()
    live.wait_for_foam()
    port, session = live.window.viewport, live.window.session
    data, layer = session.data, port._foam_layer
    coming = layer.after(session.scene.time, 2)
    for time_ in coming:  # (read ahead, as playing does)
        data.load(layer.item, time_)
    port._foam_ahead(layer, port._foam_wanted, lambda _: None)
    assert layer.made(coming[0]) is None  # standing still: nothing ahead
    data.moving = True
    try:
        port._foam_ahead(layer, port._foam_wanted, lambda _: None)
    finally:
        data.moving = False
    assert all(layer.made(t) is not None for t in coming)
    session.set_time(coming[0])
    live.wait_for_data()
    assert not port._foam_busy and live.view._things is layer.made(coming[0])


def test_a_case_closed_while_its_white_water_is_made(live, qtbot, tmp_path, monkeypatch, caplog):
    """That is given up: no error is noted, and nothing waits for it."""
    live.window.new_session()
    live.window.open_case(make_run(tmp_path / "timed", frames=4, print_interval=0.5))
    live.wait_for_data()
    live.window.look_actions["sea"].trigger()
    live.wait_for_data()
    live.wait_for_foam()
    port = live.window.viewport
    layer, closed = port._foam_layer, threading.Event()

    def picture(self, *_):
        closed.wait(30)
        return port.session.scene.get(self.item)  # (as it is read there)

    monkeypatch.setattr(type(layer), "made", lambda *_: None)
    monkeypatch.setattr(type(layer), "picture", picture)
    with caplog.at_level("WARNING", logger="lagoonviz"):
        port._update_foam()
        assert port._foam_busy
        live.window.new_session()
        closed.set()
        qtbot.waitUntil(lambda: not port._foam_busy, timeout=20_000)
        live.settle()
    assert not port.busy and layer.ok
    assert not [r.getMessage() for r in caplog.records]


def test_playing_waits_for_the_white_water(live):
    """The spray shown is that of the waves shown: the view is busy until it is made."""
    live.window.look_actions["sea"].trigger()
    live.wait_for_data()
    live.settle()
    port = live.window.viewport
    if port.view.wants_foam() is None:
        pytest.skip("no white water in this case")
    assert not port.busy
    port._foam_busy, port._foam_since = True, time.monotonic()
    assert port.busy and live.window._views_busy() and port.waits_for() == "white water"
    port._foam_since -= 60.0  # one that takes long comes later: the water goes on
    assert not port.busy
    port._foam_busy = False
    assert not port.busy
    live.window.look_actions["studio"].trigger()
    port._foam_busy = True  # (in the other looks nothing waits for it)
    assert not port.busy
    port._foam_busy = False
    live.wait_for_data()


@pytest.mark.parametrize("look", ["studio", "sea"])
@pytest.mark.parametrize("interval", [0.5, 600.0])
def test_smooth_playing_in_the_window(live, tmp_path, look, interval):
    """The wave button and Play, as a person does it: the time goes on, pictures between
    the outputs are drawn, for waves and for a surge; a pause shows an output."""
    live.window.new_session()
    run = make_run(
        tmp_path / "timed", frames=12, print_interval=interval, volume=False, objects=True
    )
    live.window.open_case(run)
    live.wait_for_data()
    live.window.look_actions[look].trigger()
    live.settle()
    port, timeline = live.window.viewport, live.window.timeline
    session = live.window.session
    timeline.smooth_button.click()
    timeline.play_button.click()
    between, times = set(), set()
    until = time.monotonic() + 30.0
    while time.monotonic() < until and min(len(between), len(times)) < 6:
        live.settle()
        times.add(session.scene.time)
        between |= {(k.index, k.share) for k in port._shown_keys.values() if k.share}
    assert len(between) >= 6 and len(times) >= 6
    timeline.play_button.click()
    live.wait_for_data()
    assert not any(k.share for k in port._shown_keys.values())
    assert np.isclose(timeline.times, session.scene.time).any()
    timeline.smooth_button.click()
    live.window.look_actions["studio"].trigger()
    live.wait_for_data()


def test_a_lost_picture_is_asked_for_again(live, tmp_path):
    live.window.new_session()
    live.window.open_case(make_run(tmp_path / "timed", frames=4, print_interval=0.5))
    live.wait_for_data()
    port = live.window.viewport
    item = next(i for i in port._wanted if i.startswith("free_surface"))
    shown = port._shown_keys.pop(item)  # as if it had never come
    live.window.session.data.cache.clear()
    assert port.busy and not port.loader.coming(shown)
    assert live.window._views_wait_for() == "Free surface"
    live.wait_for_data()
    assert port._shown_keys[item] == shown and not port.busy


def test_white_water_in_the_window(live, tmp_path, monkeypatch):
    """Made in a thread for the time shown, the newest one asked for; off with its
    setting and with the look."""
    from lagoonviz.render.foam_layer import FoamLayer

    def breaking(_layer, field, *_):  # (nothing breaks in the test run)
        field[:] = np.maximum(field, 0.5)

    monkeypatch.setattr(FoamLayer, "_paint_breaking", breaking)
    live.window.new_session()
    live.window.open_case(make_run(tmp_path / "timed", frames=8, print_interval=0.5))
    live.wait_for_data()
    live.window.look_actions["sea"].trigger()
    live.wait_for_data()
    live.wait_for_foam()
    assert live.viewport._foam_layer.ok
    assert live.view._water.has_foam
    for _ in range(3):  # stepping on faster than they are made
        live.key(Qt.Key_Right, Qt.ControlModifier)
    live.wait_for_data()
    live.wait_for_foam()
    assert live.viewport._foam_wanted[0] == live.window.session.scene.time
    live.window.session.set_property("free_surface-1", "foam", "none")
    live.wait_for_data()
    # (what the water made wet is still asked for, but nothing white is drawn)
    assert live.view._foam_amount(live.view._shown["free_surface-1"]) == 0
    assert live.view._roller is None
    live.window.session.set_property("free_surface-1", "foam", "heavy")
    live.wait_for_data()
    live.wait_for_foam()
    assert live.view._water.has_foam
    live.window.look_actions["studio"].trigger()
    live.wait_for_data()
    assert live.view.wants_foam() is None


# ======================================================================== the legend
def test_the_view_bars_follow_the_items(live, qtbot):
    """The colour bars by the 3D view: an item's title and ticks, View → Legend."""
    session, strip = live.window.session, live.viewport.colorbars
    session.set_property("free_surface-1", "variable", "eta")
    qtbot.waitUntil(lambda: len(strip.entries) >= 1, timeout=10000)
    session.set_properties("free_surface-1", legend_title=r"$\eta$ [m]", legend_ticks=3)
    qtbot.waitUntil(lambda: any(e.label == "η [m]" for e in strip.entries), timeout=10000)
    entry = next(e for e in strip.entries if e.label == "η [m]")
    assert len(entry.ticks) == 3 and strip.height() > 30
    strip.grab()  # paints without errors
    session.set_legend(view="off")
    qtbot.waitUntil(lambda: not strip.entries, timeout=10000)
    session.set_legend(view="below the view")
    session.set_properties("free_surface-1", legend=False)
    qtbot.waitUntil(lambda: all(e.label != "η [m]" for e in strip.entries), timeout=10000)


def test_switching_faster_than_it_is_drawn(live, tmp_path, caplog):
    """Weather, seasons, floods, people, looks and the time changed one after the other
    without waiting, in a run with outputs without water: nothing fails, and what is left
    in the end is what the settings say. Then another case, while it is still at work."""
    import beach_case

    window = live.window
    window.new_session()
    window.open_case(beach_case.make(tmp_path / "beach", empty=(0, 3)))
    live.wait_for_data()
    window.look_actions["sea"].trigger()
    session, pick = window.session, np.random.default_rng(4)
    changes = [
        lambda: session.set_sky(str(pick.choice(["day", "storm", "evening", "night"]))),
        lambda: session.set_sea_look(season=str(pick.choice(["summer", "autumn", "winter"]))),
        lambda: session.set_sea_look(rain=float(pick.uniform(0, 1)), mist=0.3),
        lambda: session.set_sea_look(mud=float(pick.uniform(0, 1)), debris=2.0, depths=3.0),
        lambda: session.set_sea_look(mud=0.0, debris=0.0, depths=0.0),
        lambda: session.set_sea_look(people=2.0, cars=2.0),
        lambda: session.set_sea_look(people=0.0, cars=0.0),
        lambda: session.set_sea_look(wet=bool(pick.integers(2)), rollers=bool(pick.integers(2))),
        lambda: session.set_sea_look(grass=bool(pick.integers(2)), land=bool(pick.integers(2))),
        lambda: session.set_property("free_surface-1", "foam", str(pick.choice(["none", "heavy"]))),
        lambda: session.set_time(float(pick.choice(window.timeline.times))),
        lambda: window.look_actions[
            str(pick.choice(["sea", "harbour", "wave_basin", "studio"]))
        ].trigger(),
    ]
    with caplog.at_level("WARNING", logger="lagoonviz"):
        for k in range(48):
            changes[int(pick.integers(len(changes)))]()
            if k % 3 == 0:
                live.settle()
        window.look_actions["sea"].trigger()
        session.set_property("free_surface-1", "foam", "heavy")
        session.set_sea_look(wet=True, rollers=True, land=False)
        session.set_time(4.0)
        live.wait_for_data()
        live.wait_for_foam()
        live.settle()
        assert live.view._roller is not None and live.view._water.wet_box[2] > 0
        session.set_time(8.0)
        live.canvas.request_draw()
        window.new_session()  # while the white water of the last one is being made
        live.settle()
        window.open_case(beach_case.make(tmp_path / "again"))
        live.wait_for_data()
        live.settle()
    assert not [r.getMessage() for r in caplog.records if r.levelname in ("ERROR", "CRITICAL")]
    assert not caplog.records, [r.getMessage() for r in caplog.records]
    window.look_actions["studio"].trigger()
    live.wait_for_data()


def test_drawing_on_a_case_in_utm(live, tmp_path):
    """The view counts from near the case; what is drawn on it goes into the set-up in the
    coordinates of its files, and is drawn back where the pointer is."""
    import far_case

    window, port = live.window, live.viewport
    window.new_session()
    window.open_case(far_case.run(tmp_path / "far", far_case.FAR))
    live.wait_for_data()
    port.set_2d(True, "top")
    live.wait_for_data()
    live.settle()
    drawn, sent, sketched = [], [], []
    port.domainDrawn.connect(sent.append)
    outline = port.view.set_outline
    port.view.set_outline = lambda p: (drawn.append(p), outline(p))
    port.start_domain_drawing()
    live.drag(live.at(0.02, 0.05), live.at(0.98, 0.95))
    port.view.set_outline = outline
    assert sent, "nothing drawn"
    x0, x1, y0, y1 = sent[-1]
    assert far_case.FAR[0] - 200 < x0 < x1 < far_case.FAR[0] + 500
    assert far_case.FAR[1] - 200 < y0 < y1 < far_case.FAR[1] + 500
    shown = [p for p in drawn if p is not None][-1]
    assert abs(np.asarray(shown)[:, :2]).max() < 1000
    # a sketch over it: the points of a line, given as the files count
    was = port.view.set_sketch
    port.view.set_sketch = lambda lines, dots=None, **k: sketched.append((lines, dots))
    port.start_line_drawing(points=[(x0, y0), (x1, y1)])
    port.view.set_sketch = was
    port.stop_line_drawing()
    dots = np.asarray(sketched[-1][1])
    assert abs(dots[:, :2]).max() < 1000
    port.set_2d(False)


# ======================================================================== another run
def test_another_run_is_seen_from_the_same_place(live, tmp_path):
    """Same view for another run: the camera stays, in its place, and Undo brings back the
    run and the camera it was seen with."""
    session, window = live.window.session, live.window
    case = next(i.id for i in session.scene if i.kind == "case")
    live.zoom(4)
    before, forward = live.position.copy(), live.forward.copy()
    other = make_run(tmp_path / "other", frames=3)
    window.show_same_view(other, case)
    live.wait_for_data()
    live.settle()
    np.testing.assert_allclose(live.position, before, atol=1e-6)
    np.testing.assert_allclose(live.forward, forward, atol=1e-6)
    assert live.seen() > 0.15
    live.zoom(-6)
    assert np.linalg.norm(live.position - before) > 0.1
    window.act_undo.trigger()
    live.wait_for_data()
    live.settle()
    np.testing.assert_allclose(live.position, before, atol=1e-6)
    assert case in session.scene and live.seen() > 0.15


def test_compared_each_view_has_its_own_run_alone(live, tmp_path):
    """A frame that came after the view was given to the other run was shown there too."""
    session, window = live.window.session, live.window
    case = next(i.id for i in session.scene if i.kind == "case")
    session.add_slice("y")  # (its frame is not there yet)
    window.show_same_view(make_run(tmp_path / "other", frames=3), case, beside=True)
    live.wait_for_data()
    live.settle()
    for view, owner in ((window.viewport, case), (window.viewport2, "case-2")):
        assert view.view.item_ids
        assert {session.data.case_item(i).id for i in view.view.item_ids} == {owner}
