"""GUI tests (offscreen). The GUI must only drive the core through Session."""

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QLineEdit
from reef3d_fixtures import show_plots

from lagoonviz.core import Session
from lagoonviz.gui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False  # no modal dialog when the test closes the window
    qtbot.addWidget(win)
    win.show()
    return win


def test_panels_exist(window):
    assert set(window.docks) == {
        "scene",
        "properties",
        "plots",
        "profiles",
        "verticals",
        "timeline",
        "console",
        "setup",
        "run",
    }
    # as LAGOON starts: the timeline alone at the bottom (View shows the others)
    bottom = [n for n in ("plots", "profiles", "run", "console", "timeline")
              if not window.docks[n].isHidden()]  # fmt: skip
    assert bottom == ["timeline"]
    assert window.viewports.objectName() == "viewports"
    assert window.viewport.objectName() == "viewport"
    assert window.windowTitle() == "Untitled - LAGOON"


def test_add_action_updates_tree_and_selects(window):
    window.add_actions["free_surface"].trigger()
    tree = window.scene_tree.tree
    assert tree.topLevelItemCount() == 1
    assert window.scene_tree.selected_id() == "free_surface-1"
    assert window.properties.item_id == "free_surface-1"
    assert window.windowTitle().endswith("* - LAGOON")


def test_undo_redo_actions(window):
    window.add_actions["gauge"].trigger()
    assert window.act_undo.isEnabled() and window.act_undo.text() == "&Undo Add Gauge"
    window.act_undo.trigger()
    assert window.scene_tree.tree.topLevelItemCount() == 0
    assert window.act_redo.isEnabled()
    window.act_redo.trigger()
    assert window.scene_tree.tree.topLevelItemCount() == 1


def test_visibility_checkbox_runs_command(window):
    item_id = window.session.add_item("slice")
    entry = window.scene_tree.tree.topLevelItem(0)
    entry.setCheckState(0, Qt.Unchecked)
    assert window.session.scene.get(item_id).visible is False
    assert window.session.stack.undo_label == "Hide"


def test_properties_editor_runs_command(window):
    item_id = window.session.add_item("free_surface")
    window.properties.editors["colormap"].setCurrentText("viridis")
    assert window.session.scene.get(item_id).properties["colormap"] == "viridis"
    window.properties.editors["opacity"].setValue(0.4)
    assert window.session.scene.get(item_id).properties["opacity"] == pytest.approx(0.4)
    # a change made in a script shows up in the panel
    window.session.set_property(item_id, "colormap", "greys")
    assert window.properties.editors["colormap"].currentText() == "greys"


def test_console_runs_python_and_logs_commands(window):
    window.console.run("session.add_item('gauge', x=2.5)")
    assert "gauge-1" in window.session.scene
    log = window.console.log.toPlainText()
    assert "session.add_item('gauge', x=2.5)" in log
    window.console.run("1/0")
    assert "ZeroDivisionError" in window.console.log.toPlainText()


def test_timeline_click_jumps_to_the_click(window, reef3d_run, qtbot):
    from PySide6.QtCore import QPoint

    window.open_case(reef3d_run)
    slider = window.timeline.slider
    slider.resize(400, slider.height())
    slider.setValue(slider.minimum())
    x = slider.width() - 1  # the far end, away from the handle
    qtbot.mouseClick(slider, Qt.LeftButton, pos=QPoint(x, slider.height() // 2))
    assert slider.value() == slider.value_at(x) == slider.maximum()


def test_pressing_beside_the_handle_while_playing_drags(window, reef3d_run, qtbot):
    """Held beside the handle, Qt's slider stepped towards the mouse again and again
    while playing moved the handle away: it jumped back and forth, never forward."""
    from PySide6.QtCore import QPoint

    window.open_case(reef3d_run)
    timeline, slider = window.timeline, window.timeline.slider
    slider.resize(400, slider.height())
    timeline.go_to_frame(0)
    middle = QPoint(slider.width() // 2, slider.height() // 2)
    qtbot.mousePress(slider, Qt.LeftButton, pos=middle)
    assert slider.isSliderDown() and slider.value() == slider.value_at(middle.x())
    held = slider.value()
    window.session.set_time(float(timeline.times[0]))  # playing shows another frame
    timeline._advance()  # and does not step while held
    assert slider.value() == held
    qtbot.mouseRelease(slider, Qt.LeftButton, pos=middle)
    assert not slider.isSliderDown()
    assert timeline.frame_of(window.session.scene.time) == held  # plays on from here


def test_holding_the_slider_pauses_playing(window, reef3d_run):
    """Playing and dragging the slider used to fight: the handle jumped back and forth."""
    window.open_case(reef3d_run)
    timeline = window.timeline
    timeline.go_to_frame(0)
    timeline.slider.setSliderDown(True)
    timeline._advance()
    assert timeline.frame_of(window.session.scene.time) == 0  # waits while held
    timeline.slider.setValue(2)  # dragged to frame 2
    window.session.set_time(float(timeline.times[1]))  # a frame arriving meanwhile
    assert timeline.slider.value() == 2  # the handle stays under the mouse
    timeline.slider.setSliderDown(False)
    timeline.go_to_frame(2)
    timeline._advance()
    assert timeline.frame_of(window.session.scene.time) == 0  # on from there (wraps)


def test_slider_keeps_its_width_while_playing(window, reef3d_run):
    """The time label used to resize with each text, and the slider with it: the
    handle jiggled back and forth while playing."""
    window.open_case(reef3d_run)
    timeline = window.timeline
    widths = set()
    for frame in range(3):
        timeline.go_to_frame(frame)
        parts = (timeline.label, timeline.frame_box, timeline.total_label)
        widths.add(tuple(part.width() for part in parts))
        for part in (timeline.label, timeline.total_label):
            assert part.sizeHint().width() <= part.width() + 1
    assert len(widths) == 1


def test_timeline_sets_time(window):
    window.timeline.slider.setValue(500)
    assert window.session.scene.time == pytest.approx(30.0)
    window.session.set_time(15.0)
    assert window.timeline.slider.value() == 250


def test_save_open_and_export_script(window, tmp_path):
    item_id = window.session.add_item("free_surface", colormap="balance")
    path = tmp_path / "case.lagoon-session"
    assert window.save_session_to(path)
    assert window.windowTitle() == "case.lagoon-session - LAGOON"

    window.session.remove_item(item_id)
    window.open_session(path)
    assert item_id in window.session.scene
    assert not window.dirty

    window.session.set_property(item_id, "opacity", 0.5)
    script = tmp_path / "replay.py"
    window.export_script(script)
    replayed = Session.from_script(script.read_text())
    assert replayed.scene.to_dict() == window.session.scene.to_dict()


def test_layout_saved_between_runs(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    first = MainWindow(Session(), settings=settings)
    qtbot.addWidget(first)
    assert first.docks["console"].isHidden()  # the timeline alone at the bottom
    first.docks["console"].show()
    first.close()
    second = MainWindow(Session(), settings=settings)
    qtbot.addWidget(second)
    assert not second.docks["console"].isHidden()
    second.reset_layout()
    assert second.docks["console"].isHidden() and not second.docks["timeline"].isHidden()


def test_ticked_time_series_bring_up_their_panel(window, tmp_path):
    """The Plots panel starts hidden; ticking time series (or free surface lines)
    shows their panel, as they draw nowhere else."""
    from reef3d_fixtures import make_run

    window.open_case(str(make_run(tmp_path / "run", series=True, profiles=True)))
    assert window.docks["plots"].isHidden()
    series = next(i for i in window.session.scene if i.kind == "series")
    window.session.set_visible(series.id, True)
    assert not window.docks["plots"].isHidden()
    window.docks["profiles"].hide()
    profile = next(i for i in window.session.scene if i.kind == "profile")
    window.session.set_visible(profile.id, True)
    assert not window.docks["profiles"].isHidden()


# ----------------------------------------------------------------- phase 1: cases
def test_viewport_placeholder_without_screen(window):
    from lagoonviz.gui.panels.viewport import ViewportPlaceholder

    assert isinstance(window.viewport, ViewportPlaceholder)
    assert "offscreen" in window.viewport.reason


def test_open_case_fills_scene_and_timeline(window, reef3d_run):
    case_id = window.open_case(reef3d_run)
    assert case_id == "case-1"
    kinds = [i.kind for i in window.session.scene]
    assert kinds == ["case", "bathymetry", "free_surface", "volume"]
    tree = window.scene_tree.tree
    assert tree.topLevelItemCount() == 1  # the case, with its items below it
    assert [tree.topLevelItem(0).child(i).text(0) for i in range(3)] == [
        "Bed",
        "Free surface",
        "Volume",
    ]
    timeline = window.timeline
    assert timeline.n_frames == 3 and not timeline.end.isVisibleTo(window)
    timeline.step(1)
    assert window.session.scene.time == 1
    timeline.go_to_frame(10)
    assert window.session.scene.time == 2
    assert timeline.position_text() == "frame 2 / 2"
    # the frame number typed: Return goes there
    timeline.frame_box.setText("1")
    timeline.frame_box.returnPressed.emit()
    assert window.session.scene.time == 1 and timeline.frame_box.text() == "1"
    timeline.frame_box.setText("99")  # past the end: the last frame
    timeline.frame_box.returnPressed.emit()
    assert window.session.scene.time == 2 and timeline.frame_box.text() == "2"
    timeline.slider.setValue(0)
    assert window.session.scene.time == 0
    assert "Open run" in window.act_undo.text()
    # the volume is there, switched off: Volume in the toolbar shows it
    volume = window.session.scene.get("volume-1")
    assert not volume.visible and window.add_item("volume") == volume.id and volume.visible


def test_timeline_in_seconds_with_print_interval(window, tmp_path):
    from reef3d_fixtures import make_run

    window.open_case(make_run(tmp_path / "timed", print_interval=0.5, volume=False))
    window.timeline.go_to_frame(2)
    assert window.session.scene.time == 1.0
    assert window.timeline.position_text() == "t = 1.00 s  (frame 2 / 2)"


def test_camera_keyframes(window, reef3d_run):
    window.open_case(reef3d_run)
    session, timeline = window.session, window.timeline
    if getattr(window.viewport, "view", None) is None:  # no GPU: a saved camera instead
        session.set_camera({"position": [0.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0]})
    assert not timeline.path_button.isEnabled() and not window.act_camera_path.isEnabled()
    window.dirty = False
    timeline.go_to_frame(0)
    timeline.key_button.click()
    timeline.go_to_frame(2)
    window.act_add_key.trigger()
    assert [k["time"] for k in session.scene.camera_keys] == [0.0, 2.0]
    assert timeline.slider.markers == [0, 2]
    timeline.slider.grab()  # the markers paint
    assert timeline.path_button.isChecked() and window.act_camera_path.isChecked()
    assert window.windowTitle().endswith("* - LAGOON")  # keyframes are worth saving
    timeline.path_button.click()
    assert not session.scene.camera_path and not window.act_camera_path.isChecked()
    window.act_camera_path.trigger()
    assert session.scene.camera_path and timeline.path_button.isChecked()
    timeline.go_to_frame(1)
    view = getattr(window.viewport, "view", None)
    if view is not None:  # the 3D view is where the path is
        np.testing.assert_allclose(
            view.camera_state()["position"], session.camera_at()["position"], atol=1e-5
        )
    assert timeline.key_here() is None and not window.remove_camera_key()
    timeline.go_to_frame(2)
    assert window.remove_camera_key()
    assert timeline.slider.markers == [0]
    window.act_clear_keys.trigger()
    assert timeline.slider.markers == [] and not timeline.path_button.isEnabled()
    assert not window.act_remove_key.isEnabled()
    window.act_orbit.trigger()  # once around over the timeline (0 to 2 s)
    keys = session.scene.camera_keys
    assert len(keys) == 13 and keys[0]["time"] == 0.0 and keys[-1]["time"] == 2.0
    assert timeline.path_button.isChecked() and len(timeline.slider.markers) == 3  # 3 frames


def test_playback_advances_and_wraps(window, reef3d_run):
    window.open_case(reef3d_run)
    window.timeline._advance()
    assert window.session.scene.time == 1
    window.timeline.go_to_frame(2)
    window.timeline._advance()
    assert window.session.scene.time == 0


def test_properties_list_data_variables(window, reef3d_run):
    window.open_case(reef3d_run)
    window.scene_tree.select("free_surface-1")
    combo = window.properties.editors["variable"]
    choices = [combo.itemText(i) for i in range(combo.count())]
    assert choices == ["Solid colour", "velocity", "velocity.x", "velocity.y", "velocity.z", "eta"]
    combo.setCurrentText("velocity.x")
    props = window.session.scene.get("free_surface-1").properties
    assert props["variable"] == "velocity.x"
    # the Fit range button sits directly under Range max
    from PySide6.QtWidgets import QFormLayout

    fit = window.properties.fit_button
    form = fit.parentWidget().layout()
    assert isinstance(form, QFormLayout)
    vmax_row = form.getWidgetPosition(window.properties.editors["vmax"])[0]
    assert form.getWidgetPosition(fit)[0] == vmax_row + 1
    fit.click()
    assert props["auto_range"] is False and props["vmin"] < props["vmax"]
    assert "frames" in window.properties.info.text()


def test_case_exaggeration_slider_and_sync(window, reef3d_run):
    case_id = window.open_case(reef3d_run)
    session = window.session
    window.scene_tree.select(case_id)
    assert "sync_exaggeration" not in window.properties.editors  # the Sync button instead
    both = window.properties.editors["exaggeration"]
    both.slider.setValue(both.slider.maximum() // 2)  # log scale: the middle is 3.16
    assert session.scene.get(case_id).properties["exaggeration"] == pytest.approx(3.16)
    assert both.spin.value() == pytest.approx(3.16)
    both.spin.setValue(10.0)  # typing moves the slider
    assert both.slider.value() == both.to_position(10.0)

    bed = next(i.id for i in session.scene if i.kind == "bathymetry")
    window.scene_tree.select(bed)
    panel = window.properties
    editor = panel.editors["exaggeration"]
    assert editor.isEnabled() and editor.value() == pytest.approx(10.0)  # the case's
    assert panel.sync_button.isChecked()
    editor.spin.setValue(5.0)  # synced: moves the whole case
    assert session.scene.get(case_id).properties["exaggeration"] == pytest.approx(5.0)
    assert session.data.exaggeration("free_surface-1") == pytest.approx(5.0)

    panel.sync_button.setChecked(False)  # each item its own, starting from 5
    assert session.scene.get(case_id).properties["sync_exaggeration"] is False
    editor.spin.setValue(2.0)
    assert session.data.exaggeration(bed) == pytest.approx(2.0)
    assert session.data.exaggeration("free_surface-1") == pytest.approx(5.0)
    session.undo()
    session.undo()  # sync back on
    assert panel.sync_button.isChecked() and editor.value() == pytest.approx(5.0)


def test_opening_a_case_shows_its_free_surface(window, reef3d_run):
    window.open_case(reef3d_run)
    assert window.scene_tree.selected_id() == "free_surface-1"
    assert window.properties.item_id == "free_surface-1"


def test_bed_colour_map_and_colour_by(window, reef3d_run):
    window.open_case(reef3d_run)
    session = window.session
    bed = next(i.id for i in session.scene if i.kind == "bathymetry")
    window.scene_tree.select(bed)
    editors = window.properties.editors
    # (it opens coloured by its depth)
    assert session.scene.get(bed).properties["variable"] == "depth"
    editors["variable"].setCurrentText("Solid colour")
    # plain sand: the colour map still works, it picks the bed's one colour
    assert editors["colormap"].isEnabled() and not editors["vmin"].isEnabled()
    editors["colormap"].setCurrentText("white")
    assert session.data.display(bed, session.data.load(bed)).color == "#ffffff"
    assert session.scene.get(bed).properties["variable"] == "none"
    editors["variable"].setCurrentText("depth")
    editors["colormap"].setCurrentText("rainbow")
    props = window.session.scene.get(bed).properties
    assert (props["variable"], props["colormap"]) == ("depth", "rainbow")
    editors["hide_wet"].setChecked(True)
    assert props["hide_wet"] is True


def test_open_case_error_is_reported(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[2]))
    assert window.open_case(tmp_path / "missing") is None
    assert "does not exist" in shown[0]
    assert len(window.session.scene) == 0


def test_save_screenshot(window, tmp_path):
    path = tmp_path / "shot.png"
    assert window.save_screenshot(path)
    assert path.read_bytes()[:4] == b"\x89PNG"
    # in the recorded script: the 3D view rendered off screen
    script = window.session.to_script()
    assert "File > Save screenshot" in script and str(path) in script
    compile(script, "<script>", "exec")


def test_export_image_sizes(window):
    """File → Export image: sizes with the 3D view's shape, from the screen's to a
    width in cm at a print resolution; too large for the GPU: not exported."""
    from lagoonviz.gui.export_image import ExportImageDialog, pixels_for, size_choices

    view = (800, 400)
    labels = [label for label, _ in size_choices(view, 2.0)]
    assert labels[0] == "As on the screen: 1600 × 800" and "3840 × 1920" in labels[3]
    assert pixels_for(("width", 3840), view, 0, 0, 0) == ((3840, 1920), 4.8, None)
    size, scale, dpi = pixels_for(("print", None), view, 0, 17.0, 300)
    assert size == (2008, 1004) and dpi == 300.0 and scale == pytest.approx(2.51)
    dialog = ExportImageDialog(window, window.session, "x.png", view, 2.0)

    def kind(combo, name):  # (findData does not find a tuple with PySide 6.12)
        return next(i for i in range(combo.count()) if combo.itemData(i)[0] == name)

    dialog.size.setCurrentIndex(kind(dialog.size, "print"))
    assert dialog.print_row.isVisibleTo(dialog) and not dialog.custom.isVisibleTo(dialog)
    assert "2008 × 1004 pixels (17.0 × 8.5 cm)" in dialog.summary.text()
    dialog.size.setCurrentIndex(kind(dialog.size, "custom"))
    dialog.custom.setValue(dialog.limit + 1)
    assert "too large" in dialog.summary.text()
    from PySide6.QtWidgets import QDialogButtonBox

    assert not dialog.buttons.button(QDialogButtonBox.Ok).isEnabled()
    dialog.custom.setValue(1000)
    dialog.remember()
    again = ExportImageDialog(window, window.session, "x.png", view, 2.0)
    assert again.size.currentData() == ("custom", None) and again.custom.value() == 1000


def test_export_image_with_cycles(window, reef3d_run, tmp_path, monkeypatch):
    """Export image's renderer: LAGOON or Blender Cycles (samples, white water, as in
    Export animation; no time and colour bars); without Blender not exported. With
    it the still is the film's frame, path traced (here a stand-in for Blender), in
    the script; there is no "Render still with Cycles" any more."""
    from PySide6.QtWidgets import QDialogButtonBox

    from lagoonviz.gui import export_image, export_movie
    from lagoonviz.gui.export_image import ExportImageDialog
    from lagoonviz.render import pathtrace

    window.open_case(reef3d_run)
    assert not hasattr(window, "act_cycles_still")
    monkeypatch.setattr(pathtrace, "find_blender", lambda: None)
    dialog = ExportImageDialog(window, window.session, "x.png", (800, 400), 1.0)
    ok = dialog.buttons.button(QDialogButtonBox.Ok)
    assert dialog.settings()["engine"] == "pygfx" and not dialog.cycles_row.isVisibleTo(dialog)
    dialog.engine.setCurrentIndex(dialog.engine.findData("cycles"))
    assert dialog.cycles_row.isVisibleTo(dialog) and not dialog.legend.isEnabled()
    assert not ok.isEnabled() and "needs Blender" in dialog.summary.text()
    settings = dialog.settings()
    assert settings["engine"] == "cycles" and settings["samples"] == 64
    assert settings["legend"] is False and settings["foam"] == "medium"
    custom = next(i for i in range(dialog.size.count()) if dialog.size.itemData(i)[0] == "custom")
    dialog.size.setCurrentIndex(custom)
    dialog.custom.setValue(dialog.limit + 1)  # Blender is not held to the GPU's limit
    assert "too large" not in dialog.summary.text()
    blender = tmp_path / "blender"
    blender.write_text("")
    monkeypatch.setattr(pathtrace, "find_blender", lambda: str(blender))
    found = ExportImageDialog(window, window.session, "x.png", (800, 400), 1.0)
    found.engine.setCurrentIndex(found.engine.findData("cycles"))
    found.samples.setValue(200)
    assert found.buttons.button(QDialogButtonBox.Ok).isEnabled()
    found.remember()
    again = ExportImageDialog(window, window.session, "x.png", (800, 400), 1.0)
    assert again.engine.currentData() == "cycles" and again.samples.value() == 200
    # exported: the film's path, one frame at the session's time, into the image
    calls = []

    def path_trace(session, path, times, settings, style, progress, blender, title):
        calls.append((path, times, settings, title))
        path.write_bytes(b"image")
        return path

    monkeypatch.setattr(export_movie, "_path_trace", path_trace)
    window.session.set_time(1.0)
    target = tmp_path / "traced.tif"
    written = window.export_image(
        target, size=(320, 160), engine="cycles", samples=32, foam="light", dpi=300
    )
    assert written == str(target) and len(calls) == 1
    path, times, settings, title = calls[0]
    assert path == target and times == [1.0] and title == "Export image"
    assert settings["samples"] == 32 and settings["foam"] == "light" and settings["dpi"] == 300
    assert export_movie.white_water_setting(window) == "light"
    script = window.session.to_script()
    assert "Export image with Blender Cycles" in script and "dpi=300.0" in script
    compile(script, "<script>", "exec")
    assert export_image is not None


def test_export_image(window, reef3d_run, tmp_path, monkeypatch):
    """The 3D view alone, drawn off screen at the size asked, as PNG or TIFF (its
    print resolution kept), with the time and colour bars, into the script."""
    pytest.importorskip("pygfx")
    from PIL import Image

    window.open_case(reef3d_run)
    png = window.export_image(tmp_path / "view.png", size=(320, 180), scale=2.0, legend=True)
    assert png and Image.open(png).size == (320, 180)
    tif = window.export_image(tmp_path / "view.tif", size=(200, 100), scale=1.0, dpi=300)
    with Image.open(tif) as image:
        assert image.size == (200, 100) and round(image.info["dpi"][0]) == 300
    # the menu asks where (its triggered(checked) is no file name)
    from lagoonviz.gui import export_image

    asked = []

    def exec_(dialog):
        asked.append(dialog.path.text())
        dialog.path.setText(str(tmp_path / "menu.png"))
        return export_image.QDialog.Accepted

    monkeypatch.setattr(export_image.ExportImageDialog, "exec", exec_)
    window.act_export_image.trigger()
    assert asked and asked[0].endswith(".png") and (tmp_path / "menu.png").is_file()
    script = window.session.to_script()
    assert "File > Export image" in script and "render_image(" in script
    assert "legend=True" in script and "dpi=300.0" in script
    compile(script, "<script>", "exec")


def test_dev_remote_runs_actions(window, reef3d_run, tmp_path):
    import json

    from lagoonviz.gui.devremote import DevRemote

    folder = tmp_path / "remote"
    remote = DevRemote(window, folder)
    request = {
        "actions": [
            {"open_case": str(reef3d_run)},
            {"frame": 2},
            {"set": ["free_surface-1", "exaggeration", 3.0]},
            {"screenshot": "a.png"},
            {"exec": "print('no code runs')"},
        ]
    }
    (folder / "request.json").write_text(json.dumps(request))
    remote._tick()
    result = json.loads((folder / "result.json").read_text())
    assert result["timeline"] == "frame 2 / 2"
    assert (folder / "a.png").is_file()
    assert result["results"][-1].startswith("ERROR unknown action 'exec'")
    assert not (folder / "request.json").exists()


# ----------------------------------------------------------------- phase 2: time series
@pytest.fixture
def series_run(tmp_path):
    from reef3d_fixtures import make_run

    return make_run(tmp_path / "body", frames=5, volume=False, print_interval=0.5, series=True)


def test_plots_show_series_and_follow_time(window, series_run, qtbot):
    from PySide6.QtCore import QPoint

    window.open_case(series_run)
    show_plots(window.session)  # (they open switched off)
    plots = window.plots
    assert plots.row_ids == ["series-1", "series-2", "series-3"]
    assert plots.linked
    plots.resize(800, 300)
    image = plots.grab().toImage()  # paints without errors
    assert image.width() == 800
    # clicking in a plot moves the scene time (and the timeline)
    x = int(plots.x_of(1.0))
    qtbot.mouseClick(plots, Qt.LeftButton, pos=QPoint(x, 100))
    assert window.session.scene.time == pytest.approx(1.0, abs=0.05)
    assert window.timeline.frame_of(window.session.scene.time) == 2
    # zoom and reset
    low, high = plots.time_window()
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QWheelEvent

    wheel = QWheelEvent(
        QPointF(x, 100),
        QPointF(x, 100),
        QPoint(0, 0),
        QPoint(0, 240),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.NoScrollPhase,
        False,
    )
    plots.wheelEvent(wheel)
    zoomed = plots.time_window()
    assert zoomed[1] - zoomed[0] < high - low
    qtbot.mouseDClick(plots, Qt.LeftButton, pos=QPoint(x, 100))
    assert plots.view is None


def test_plots_draw_their_lines_once_while_playing(window, series_run):
    """Playing redrew every line of every plot at each frame (330 ms for a gauge file
    of a long run): now only the cursor and the legend values are drawn again."""
    window.open_case(series_run)
    show_plots(window.session)  # (they open switched off)
    plots = window.plots
    plots.resize(600, 300)
    plots.grab()  # paints: lines into the cached picture
    picture = plots._static
    assert picture is not None
    for time in (0.5, 1.0, 1.5):
        window.session.set_time(time)
        plots.grab()
    assert plots._static is picture  # not drawn again
    plots.resize(700, 300)
    plots.grab()
    assert plots._static is not picture  # a new size draws the lines again


def test_probe_box(window, series_run, qtbot):
    """The Probe tool's box lists the item, the point and every value, and copies
    them; the plots have no probe row any more."""
    from PySide6.QtGui import QGuiApplication

    from lagoonviz.gui.panels.probe_box import ProbeBox

    window.open_case(series_run)
    show_plots(window.session)  # (they open switched off)
    session = window.session
    session.data.load("free_surface-1")
    probe = session.data.probe("free_surface-1", 5, (1.0, 0.0, 0.0))
    box = ProbeBox()
    qtbot.addWidget(box)
    box.set_probe(probe)
    names = [box.table.item(r, 0).text() for r in range(box.table.rowCount())]
    assert names[:3] == ["x", "y", "z"] and "eta" in names
    assert box.title.text() == probe.name and box.copy_button.isEnabled()
    box.copy()
    assert QGuiApplication.clipboard().text() == probe.text()
    assert box.isWindow()  # floating: the 3D view keeps its size
    with qtbot.waitSignal(box.closed, timeout=1000):
        box.show()
        box.close()  # closing the window ends Probe
    box.clear("Nothing there")
    assert box.table.rowCount() == 0 and not box.copy_button.isEnabled()
    assert box.note.text() == "Nothing there"
    plots = window.plots
    labels = [plots.show_box.itemText(i) for i in range(plots.show_box.count())]
    assert not any("Probe" in label for label in labels) and "probe" not in plots.row_ids
    window.viewport.set_probing(True)  # the placeholder without a GPU: no error


def test_hidden_series_leave_the_plot(window, series_run):
    window.open_case(series_run)
    show_plots(window.session)  # (they open switched off)
    window.session.set_visible("series-2", False)
    assert window.plots.row_ids == ["series-1", "series-3"]
    window.session.set_property("series-1", "columns", "P2, P3")
    assert [t.name for t in window.plots._rows[0][1]] == ["P2", "P3"]


def test_series_properties_list_files(window, series_run):
    window.open_case(series_run)
    show_plots(window.session)  # (they open switched off)
    window.scene_tree.select("series-2")
    combo = window.properties.editors["source"]
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert "NHFLOW Body 0 forces (REEF3D_6DOF_forces_0.dat)" in labels
    assert "Columns: Fx, Fy, Fz" in window.properties.info.text()


def test_empty_plot_paints_hint(window):
    window.plots.resize(400, 200)
    assert window.plots.row_ids == []
    window.plots.grab()


def test_theme_switches_now_and_is_remembered(window):
    from lagoonviz.gui.theme import COLORS, THEMES

    window.theme_actions["dark"].trigger()
    assert window.settings.value("view/theme") == "dark"
    assert (
        window.theme_actions["dark"].isChecked() and not window.theme_actions["light"].isChecked()
    )
    assert COLORS["base"] == THEMES["dark"]["base"]  # applied at once, no restart
    assert window.settings.value("view/look") == "ocean"  # the 3D view follows
    window.theme_actions["light"].trigger()
    assert COLORS == THEMES["light"] and window.settings.value("view/look") == "studio"


def test_themes_apply(qapp):
    from lagoonviz.gui.theme import COLORS, SERIES_COLORS, THEMES, apply_theme

    assert apply_theme(qapp, "dark") == "dark" and COLORS["base"] == THEMES["dark"]["base"]
    assert SERIES_COLORS[0] == "#5aa2e6"
    assert apply_theme(qapp, "nonsense") == "light" and COLORS == THEMES["light"]


def test_add_slice_from_toolbar(window, reef3d_run):
    window.open_case(reef3d_run)
    window.add_actions["slice"].trigger()
    item = window.session.scene.get("slice-1")
    assert item.properties["normal"] == "y" and item.properties["position"] == 2.0
    assert window.scene_tree.selected_id() == "slice-1"
    combo = window.properties.editors["variable"]
    choices = [combo.itemText(i) for i in range(combo.count())]
    assert "pressure" in choices and "velocity.z" in choices


def test_add_menus_choose_the_data(window, tmp_path):
    """Add → Bed (iso-surface, ...) lists Automatic and the outputs of the open cases;
    choosing one makes the item of it. The toolbar button keeps its click."""
    from PySide6.QtWidgets import QToolButton
    from reef3d_fixtures import make_run

    root = make_run(tmp_path / "run", frames=2)
    make_run(root, solver="SFLOW", frames=2, volume=False)
    window.open_case(root)
    action = window.add_actions["bathymetry"]
    menu = action.menu()
    assert menu is not None
    menu.aboutToShow.emit()
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert texts[0] == "Automatic" and len(texts) == 3
    chosen = next(a for a in menu.actions() if "SFLOW" in a.text())
    chosen.trigger()
    beds = [i for i in window.session.scene if i.kind == "bathymetry"]
    assert any(i.properties.get("dataset") == "sflow_bed" for i in beds)
    iso = window.add_actions["iso_surface"].menu()
    iso.aboutToShow.emit()
    assert any("volume" in a.text().lower() for a in iso.actions())
    button = window.toolbar.widgetForAction(action)
    assert isinstance(button, QToolButton)
    assert button.popupMode() == QToolButton.MenuButtonPopup
    before = len(list(window.session.scene))
    action.trigger()  # a click: automatic, as before
    assert len(list(window.session.scene)) == before + 1


def test_a_statistics_map_from_the_add_menu(window, tmp_path, qtbot):
    """Add → Statistics works the map out in a worker thread, then shows it; its
    Compute button does it again."""
    from reef3d_fixtures import make_run

    root = make_run(tmp_path / "run", frames=4, print_interval=0.5, volume=False)
    window.open_case(root)
    window.add_actions["statistics"].trigger()
    session = window.session
    item = next(i.id for i in session.scene if i.kind == "statistics")
    qtbot.waitUntil(lambda: session.data.dataset(item) is not None, timeout=20000)
    assert session.scene.get(item).properties["variable"] == "Hs"
    # the new item is selected since it was added: its Properties follow the finished map
    assert window.properties.item_id == item
    qtbot.waitUntil(lambda: "outputs" in window.properties.info.text(), timeout=5000)
    assert window.properties.editors["variable"].currentData() == "Hs"


def test_viewport_look_is_remembered(window):
    window.look_actions["ocean"].trigger()
    assert window.settings.value("view/look") == "ocean"
    assert window.look_actions["ocean"].isChecked()


def test_the_sky_is_the_sea_looks_only(window):
    """View > Sun and sky: the weather, shown for the look that has one."""
    dialog = window.show_sun_dialog()
    window.set_viewport_look("studio")
    assert dialog.sky.isHidden()
    dialog.look = lambda: "sea"  # (no 3D view here to have a look)
    dialog.show_sun()
    assert not dialog.sky.isHidden() and dialog.sky.currentData() == "fair"
    assert window.session.scene.sky is None
    dialog.sky.setCurrentIndex(dialog.sky.findData("overcast"))
    assert window.session.scene.sky == "overcast"
    dialog.sky.setCurrentIndex(dialog.sky.findData("fair"))
    assert window.session.scene.sky is None  # the look's own again


def test_the_sea_looks_settings(window):
    """View > Sea look: on, off and the short waves, grey in the other looks."""
    window.set_viewport_look("studio")
    dialog, scene = window.show_sea_dialog(), window.session.scene
    assert not dialog.settings.isEnabled() and not dialog.other.isHidden()
    dialog.choose["sea"].click()
    assert window.settings.value("view/look") == "sea"
    assert dialog.settings.isEnabled() and dialog.other.isHidden()
    boxes = dialog.boxes
    assert boxes["ocean"].isChecked() and boxes["spray"].isChecked()
    assert not boxes["grass"].isChecked() and dialog.amounts["ripples"].value() == 100
    assert not dialog.own.isEnabled()
    boxes["ocean"].click()
    boxes["grass"].click()
    dialog.amounts["ripples"].setValue(40)
    assert scene.sea_look == {
        "ocean": False,
        "ripples": 0.4,
        "looks": {"sea": {"grass": True}},
    }
    strength = dialog.amounts["spray_strength"]
    assert strength.maximum() == 500 and dialog.amounts["ripples"].maximum() == 200
    strength.setValue(150)
    assert scene.sea_look["spray_strength"] == 1.5 and strength.isEnabled()
    boxes["spray"].click()  # off: its slider is grey
    assert not strength.isEnabled() and strength.value() == 150
    dialog.amounts["foam"].setValue(35)  # the white on the water, and how long it stays
    dialog.amounts["foam_life"].setValue(250)
    assert (scene.sea_look["foam"], scene.sea_look["foam_life"]) == (0.35, 2.5)
    waves = dialog.amounts["wind_waves"]  # in centimetres
    assert waves.value() == 0 and waves.maximum() == 300 and waves.suffix() == " cm"
    waves.setValue(80)
    assert scene.sea_look["wind_waves"] == 0.8
    window.session.set_sea_look(ocean=True)  # a script: the window follows
    assert boxes["ocean"].isChecked()
    dialog.own.click()
    assert scene.sea_look == {} and dialog.amounts["ripples"].value() == 100
    dialog.close()


def test_the_harbour_looks_settings(window, tmp_path):
    """The same window: what that look has by itself, its ships and quays."""
    from harbour_case import make

    session = window.session
    window.set_viewport_look("studio")
    dialog = window.show_sea_dialog()
    dialog.choose["harbour"].click()
    assert window.settings.value("view/look") == "harbour" and dialog.settings.isEnabled()
    boxes = dialog.boxes
    everything = ("ocean", "spray", "grass", "land", "trees", "houses", "film")
    assert all(boxes[k].isChecked() for k in everything)
    boxes["trees"].click()
    assert session.scene.sea_look == {"looks": {"harbour": {"trees": False}}}
    assert not boxes["trees"].isChecked() and boxes["houses"].isChecked()
    window.set_viewport_look("sea")  # each look its own
    assert not boxes["land"].isChecked() and boxes["ocean"].isChecked()
    boxes["land"].click()  # a coast there too: grass and trees come with it
    assert all(boxes[k].isChecked() for k in ("grass", "trees", "houses"))
    boxes["land"].click()
    assert not boxes["grass"].isChecked()
    window.set_viewport_look("harbour")
    assert boxes["land"].isChecked() and not boxes["trees"].isChecked()
    dialog.own.click()
    assert session.scene.sea_look == {} and boxes["trees"].isChecked()
    assert not dialog.ships.isEnabled()  # no bodies yet
    session.open_case(make(tmp_path / "harbour"))
    assert dialog.ships.isEnabled()
    dialog.ships.setCurrentIndex(dialog.ships.findData("tanker"))
    assert session.scene.get("body-1").properties["ship"] == "tanker"
    session.undo()
    assert dialog.ships.currentData() == "as computed"
    # a quay clicked point by point: one for each stretch
    dialog.deep.setValue(80)
    window.viewport.lineDrawn.emit("river", [(0, 0), (1, 1)])  # not ours
    window.viewport.lineDrawn.emit("quay", None)  # Esc
    assert not session.scene.quays and not dialog.remove.isEnabled()
    window.viewport.lineDrawn.emit("quay", [(150, 150), (0, 150), (-150, 150)])
    assert [q["deep"] for q in session.scene.quays] == [80, 80] == [80] * dialog.quays.count()
    assert session.scene.quays[0]["start"] == (0, 150)  # the water on the right-hand side
    dialog.quays.setCurrentRow(0)
    dialog.remove.click()
    assert [q["start"] for q in session.scene.quays] == [(-150, 150)]
    dialog.close()


def test_the_wave_basin_looks_settings(window):
    """Only what there is in a hall, kept for this look alone."""
    session = window.session
    window.set_viewport_look("sea")
    dialog = window.show_sea_dialog()
    assert dialog.groups["Wave basin"].isHidden() and not dialog.groups["Surroundings"].isHidden()
    session.set_sea_look(ripples=1.5)
    window.set_viewport_look("wave_basin")
    boxes = dialog.boxes
    assert not dialog.groups["Wave basin"].isHidden() and dialog.quayside.isHidden()
    assert all(dialog.groups[g].isHidden() for g in ("Surroundings", "Weather and season"))
    assert boxes["ocean"].isHidden() and not boxes["spray"].isHidden()
    assert all(boxes[k].isChecked() for k in ("hall", "fittings", "caustics", "film"))
    assert dialog.amounts["ripples"].value() == 0  # (the Sea look's are not the basin's)
    dialog.amounts["ripples"].setValue(30)
    boxes["fittings"].click()
    dialog.sliders["soft_light"].setValue(60)
    own = {"ripples": 0.3, "fittings": False, "soft_light": 0.6}
    assert session.scene.sea_look == {"ripples": 1.5, "looks": {"wave_basin": own}}
    window.set_viewport_look("sea")
    assert dialog.amounts["ripples"].value() == 150 and not boxes["ocean"].isHidden()
    dialog.close()
    sun = window.show_sun_dialog()
    assert "hall" not in sun.note.text()
    sun.look = lambda: "wave_basin"  # (no 3D view here to have a look)
    sun.show_sun()
    assert "hall" in sun.note.text() and sun.sky.isHidden()
    sun.close()


def test_captions_in_their_window(window, tmp_path):
    """View > Captions: words, and a number read from the run."""
    from harbour_case import make

    folder = make(tmp_path / "harbour")
    (folder / "REEF3D_CORAL").mkdir()
    (folder / "REEF3D_CORAL" / "berth.dat").write_text("# t x a_T b_T\n0 1 10 20\n1 3 40 30\n")
    session = window.session
    session.open_case(folder)
    session.set_time(1.0)
    dialog = window.show_captions_dialog()
    assert not dialog.none.isEnabled() and not dialog.remove.isEnabled()
    dialog.fields["title"].setText("Berth")
    dialog.fields["title"].editingFinished.emit()
    dialog.add.click()
    source, column = dialog.table.cellWidget(0, 1), dialog.table.cellWidget(0, 2)
    source.setCurrentIndex(source.findData("coral_berth"))
    assert [column.itemText(k) for k in range(column.count())] == ["x", "a_T", "b_T"]
    column.setCurrentText("*_T")
    column.lineEdit().editingFinished.emit()
    number = session.scene.captions["numbers"][0]
    assert (number["source"], number["columns"], number["value"]) == ("coral_berth", "*_T", None)
    assert dialog.table.cellWidget(0, 8).text() == "40.0"
    source.setCurrentIndex(0)  # a fixed number
    column.setCurrentText("8")
    column.lineEdit().editingFinished.emit()
    assert session.scene.captions["numbers"][0]["value"] == 8.0
    session.set_captions(title="By a script")  # the window follows
    assert dialog.fields["title"].text() == "By a script" and dialog.table.rowCount() == 1
    dialog.remove.click()
    assert session.scene.captions["numbers"] == []
    dialog.none.click()
    assert session.scene.captions == {} and dialog.fields["title"].text() == ""
    dialog.close()


def test_the_camera_goes_with_a_body(window, reef3d_run, tmp_path):
    """View > Go with a body, and Goes with in the shots' window."""
    session = window.session
    window.open_case(reef3d_run)
    first, last = (float(t) for t in session.data.timeline()[0][[0, -1]])
    window._fill_follow_menu()
    texts = [a.text() for a in window.follow_menu.actions()]
    assert texts == ["With none", "", "No floating body in the results"]
    path = tmp_path / "m.csv"
    path.write_text(f"t,x,y,z\n{first},0,0,1\n{last},4,0,1\n")
    item = session.add_moving_body(path, name="Kayak")
    session.set_camera({"position": [0.0, -9.0, 4.0], "rotation": [0.5, 0.0, 0.0, 0.8660254]})
    window._fill_follow_menu()
    sub = window.follow_menu.actions()[-1].menu()
    assert sub.title() == "Kayak" and len(sub.actions()) == 4
    assert window.follow_body(item, "side") and session.scene.follow["mount"] == "side"
    window._fill_follow_menu()
    marked = [a.text() for a in window.follow_menu.actions()[-1].menu().actions() if a.isChecked()]
    assert marked == ["Beside it"]
    session.set_time(last)  # (the view follows)
    assert window.follow_body(None) and session.scene.follow is None
    assert not window.follow_body("free_surface-1")
    dialog = window.show_shots_dialog()
    dialog.buttons["add"].click()
    dialog._fill_follow_menu()
    kayak = dialog.follow_menu.actions()[1].menu()
    kayak.actions()[1].trigger()
    assert session.scene.shots[0]["follow"] == {"item": item, "mount": "chase", "part": 0}
    assert dialog.table.item(0, 5).text() == "behind Kayak"
    dialog.buttons["look_end"].click()
    dialog.follow_menu.actions()[0].trigger()
    assert session.scene.shots[0]["follow"] is None
    dialog.close()


def test_the_shots_window(window, reef3d_run):
    """View > Shots: made from the view and the time shown, changed, played, filmed."""
    from lagoonviz.gui.export_movie import ExportAnimationDialog

    session = window.session
    window.open_case(reef3d_run)
    first, last = (float(t) for t in session.data.timeline()[0][[0, -1]])
    dialog = window.show_shots_dialog()
    b = dialog.buttons
    assert b["add"].isEnabled() and not b["play"].isEnabled()
    session.set_time(first)
    b["add"].click()
    b["add"].click()
    assert dialog.table.rowCount() == 2 and dialog.row == 1
    one = session.scene.shots[1]
    assert one["start"] == first and one["end"] <= last and one["to"] is None
    b["ends"].click()
    assert session.scene.shots[1]["to"] is not None and b["still"].isEnabled()
    b["still"].click()
    assert session.scene.shots[1]["to"] is None
    dialog.table.cellWidget(1, 0).setText("Overview")
    dialog.table.cellWidget(1, 0).editingFinished.emit()
    dialog.table.cellWidget(1, 4).setValue(0.5)
    b["up"].click()
    assert [s["name"] for s in session.scene.shots] == ["Overview", ""] and dialog.row == 0
    dialog.table.cellWidget(0, 1).setValue(last + 5)  # ends before it starts: refused
    assert session.scene.shots[0]["start"] == first and "ends after" in dialog.summary.text()
    session.set_play_range(first, last)
    b["play"].click()
    assert session.previewed_shot == 0 and window.timeline.play_button.isChecked()
    dialog.close()
    assert session.previewed_shot is None and not window.timeline.play_button.isChecked()
    assert session.scene.play_range == (first, last)  # as it was
    export = ExportAnimationDialog(window, session, "/tmp", (640, 360))
    assert export.settings()["shots"] and "2 shots" in export.summary.text()
    export.shots.setChecked(False)
    assert not export.settings()["shots"] and export.start.isEnabled()
    window.show_shots_dialog()
    b["remove"].click()
    b["remove"].click()
    assert session.scene.shots == [] and not b["remove"].isEnabled()
    assert not ExportAnimationDialog(window, session, "/tmp", (640, 360)).settings()["shots"]
    dialog.close()


def test_a_shot_keeps_colours_and_words(window, reef3d_run):
    """View > Shots, Colours as now and Captions...: for one shot; and the logo of the film."""
    session = window.session
    window.open_case(reef3d_run)
    water = next(i.id for i in session.scene if i.kind == "free_surface")
    session.set_property(water, "colormap", "turbo")
    dialog = window.show_shots_dialog()
    b = dialog.buttons
    b["add"].click()
    assert dialog.table.item(0, 6).text() == "as the 3D view" and not b["colours"].isChecked()
    b["colours"].click()
    assert b["colours"].isChecked() and dialog.table.item(0, 6).text() != "as the 3D view"
    session.set_property(water, "colormap", "ocean")
    b["play"].click()
    assert session.scene.get(water).properties["colormap"] == "turbo"
    b["play"].click()
    assert session.scene.get(water).properties["colormap"] == "ocean"
    b["captions"].click()
    words = dialog.captions
    words.fields["title"].setText("Speed")
    words.fields["title"].editingFinished.emit()
    assert session.scene.shots[0]["captions"]["title"] == "Speed" and session.scene.captions == {}
    assert "own captions" in dialog.table.item(0, 6).text()
    words.none.click()
    assert session.scene.shots[0]["captions"] is None
    b["colours"].click()
    assert session.scene.shots[0]["shows"] is None
    film = window.show_captions_dialog()
    film.logo.setCurrentIndex(film.logo.findData("REEF3D"))
    film.logo.activated.emit(film.logo.currentIndex())
    assert session.scene.captions["logo"] == "REEF3D" and film.corner.isEnabled()
    film.corner.setCurrentIndex(film.corner.findData("lower left"))
    assert session.scene.captions["logo_corner"] == "lower left"
    film.close()
    dialog.close()


def test_the_window_has_every_setting_of_the_looks(window):
    from lagoonviz.core.looks import SEA_GROUPS, SEA_OPTIONS

    assert sorted(sum(SEA_GROUPS.values(), ())) == sorted(SEA_OPTIONS)
    window.set_viewport_look("harbour")
    dialog = window.show_sea_dialog()
    assert set(dialog.boxes) | set(dialog.amounts) | set(dialog.choices) == set(SEA_OPTIONS)
    assert dialog.boxes["wake"].isChecked() and not dialog.boxes["real"].isChecked()
    # what came of asking for maps, while they are wanted
    window.viewport.mapReport.emit("OpenStreetMap not reached")
    assert dialog.report.isHidden()
    dialog.boxes["real"].click()
    assert not dialog.report.isHidden() and "not reached" in dialog.report.text()
    assert not dialog.sliders["mountains"].isEnabled()  # the map has the real ones
    assert not dialog.boxes["skerries"].isEnabled()
    dialog.boxes["real"].click()
    skerries = dialog.boxes["skerries"]
    assert skerries.isEnabled() and not skerries.isChecked()
    dialog.boxes["ocean"].click()
    assert not skerries.isEnabled()  # no islands without the sea they are in
    dialog.boxes["ocean"].click()
    assert skerries.isEnabled()
    assert dialog.report.isHidden()
    # mountains are set in metres
    spin = dialog.amounts["mountains"]
    assert spin.suffix() == " m" and spin.maximum() == 1500
    dialog.sliders["mountains"].setValue(900)
    assert window.session.set_sea_look(look="harbour")["mountains"] == 900
    assert spin.value() == 900
    spin.setValue(0)
    assert window.session.set_sea_look(look="harbour")["mountains"] == 0
    window.set_viewport_look("studio")
    dialog.close()


def test_each_look_has_its_own_sky(window):
    dialog = window.show_sun_dialog()
    dialog.look = lambda: "harbour"  # (no 3D view here to have a look)
    dialog.show_sun()
    assert dialog.sky.currentData() == "hazy" and window.session.scene.sky is None
    dialog.sky.setCurrentIndex(dialog.sky.findData("fair"))
    assert window.session.scene.sky == "fair"
    dialog.sky.setCurrentIndex(dialog.sky.findData("hazy"))
    assert window.session.scene.sky is None


def test_sun_dialog_moves_the_light(window):
    dialog = window.show_sun_dialog()
    assert window.session.scene.sun is None
    assert not dialog.own.isEnabled()
    dialog.azimuth.setValue(120.0)
    dialog.elevation.setValue(25.0)
    azimuth, elevation = window.session.scene.sun
    assert azimuth == pytest.approx(120.0)
    assert elevation == pytest.approx(25.0)
    view = getattr(window.viewport, "view", None)
    if view is not None:
        expected = np.array(window.session.sun_direction())
        assert np.allclose(view.sun_direction, expected / np.linalg.norm(expected))
    assert dialog.own.isEnabled()
    assert "session.set_sun(" in window.session.to_script()
    dialog.own.click()
    assert window.session.scene.sun is None
    assert window.show_sun_dialog() is dialog
    dialog.close()


def test_the_time_of_day(window):
    """View > Sun and sky: a clock in place of the two sliders."""
    dialog, session = window.show_sun_dialog(), window.session
    dialog.look = lambda: "sea"
    dialog.show_sun()
    assert dialog.hour_row.isHidden() and not dialog.azimuth.parentWidget().isHidden()
    dialog.clock.click()
    assert session.scene.clock.hour == 18.0 and dialog.hour.label.text() == "18:00"
    assert not dialog.hour_row.isHidden() and dialog.azimuth.parentWidget().isHidden()
    assert dialog.until_row.isHidden() and "sun is" in dialog.note.text()
    dialog.hour.setValue(12 * 12)
    assert session.scene.clock.hour == 12.0 and dialog.latitude.value() == 60.0
    assert session.scene.clock.latitude is None  # as the case has it
    dialog.latitude.setValue(70.0)
    assert session.scene.clock.latitude == 70.0 and "does not rise or set" in dialog.note.text()
    dialog.goes.setCurrentIndex(dialog.goes.findData("until"))
    dialog.until.setValue(6 * 12)
    assert session.scene.clock.until == 30.0 and dialog.until.label.text() == "06:00 next day"
    night = dialog.sky.model().item(dialog.sky.findData("night"))
    assert not night.isEnabled()  # the clock says when it is
    dialog.goes.setCurrentIndex(dialog.goes.findData("real"))
    assert session.scene.clock.real and session.scene.clock.until is None
    dialog.own.click()
    assert session.scene.clock is None and not dialog.clock.isChecked() and night.isEnabled()
    dialog.close()


def test_timeline_play_range_and_repeat(window, tmp_path):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from reef3d_fixtures import make_run

    run = make_run(tmp_path / "run", frames=6, print_interval=0.5)
    window.open_case(run)
    timeline, session = window.timeline, window.session
    timeline.busy = lambda: False
    slider = timeline.slider
    slider.resize(600, 32)
    assert slider.bounds() == (0, 5)  # the stripes at the ends
    # the stripes stand beside the handle: at the start both can be grabbed
    y = slider.height() // 2
    assert slider.stripe_x(0) < slider.x_of(0) - 5
    assert slider._stripe_at(slider.x_of(0)) is None  # a press on the handle is the handle's
    # drag the start stripe to frame 2: the range starts there, the time stays
    gap = slider.x_of(0) - slider.stripe_x(0)
    press, there = round(slider.stripe_x(0)), round(slider.x_of(2) - gap)
    QTest.mousePress(slider, Qt.LeftButton, Qt.NoModifier, QPoint(press, y))
    QTest.mouseMove(slider, QPoint(there, y))
    QTest.mouseRelease(slider, Qt.LeftButton, Qt.NoModifier, QPoint(there, y))
    assert session.scene.play_range == pytest.approx((1.0, 2.5))
    assert session.scene.time == 0.0
    assert slider.bounds() == (2, 5)
    timeline.go_to_start()
    assert session.scene.time == pytest.approx(1.0)
    # once through: playing stops at the end of the range
    timeline.repeat_button.setChecked(False)
    session.set_time(2.0)
    timeline.play_button.setChecked(True)
    timeline._advance()
    assert session.scene.time == pytest.approx(2.5)
    timeline._advance()
    assert not timeline.play_button.isChecked() and session.scene.time == pytest.approx(2.5)
    # repeat: from the end back to the start of the range
    timeline.repeat_button.setChecked(True)
    timeline.play_button.setChecked(True)  # at the end: starts again from the start
    assert session.scene.time == pytest.approx(1.0)
    session.set_time(2.5)
    timeline._advance()
    assert session.scene.time == pytest.approx(1.0)
    timeline.play_button.setChecked(False)
    # the export dialog starts from the range; a loaded session brings its range back
    from lagoonviz.gui.export_movie import ExportAnimationDialog

    dialog = ExportAnimationDialog(window, session, str(tmp_path), (640, 360))
    assert (dialog.start.value(), dialog.end.value()) == (2, 5)
    session.set_play_range()
    assert slider.bounds() == (0, 5)


def test_smooth_playing(window, tmp_path, monkeypatch):
    """At the real speed between the outputs; a pause shows the nearest output."""
    from reef3d_fixtures import make_run

    from lagoonviz.gui.panels import timeline as panel

    run = make_run(tmp_path / "run", frames=6, print_interval=0.5)
    window.open_case(run)
    session, timeline = window.session, window.timeline
    data = session.data
    assert timeline.smooth_button.isEnabled() and timeline.speed.isHidden()
    timeline.smooth_button.setChecked(True)
    assert timeline.fps.isHidden() and not timeline.speed.isHidden()
    assert data.smooth == pytest.approx(0.04) and data.between is False  # not at rest
    clock = [100.0]
    monkeypatch.setattr(panel.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(timeline, "busy", lambda: False)
    timeline.play_button.setChecked(True)
    timeline.timer.stop()
    assert data.between is True
    session.set_time(0.0)
    timeline._advance()
    assert session.scene.time == pytest.approx(0.04)
    clock[0] += 0.12  # a slower computer: the speed stays
    timeline._advance()
    assert session.scene.time == pytest.approx(0.16)
    clock[0] += 30.0  # but three pictures to an output at least
    timeline._advance()
    assert session.scene.time == pytest.approx(0.32)
    timeline.speed.setValue(0.5)
    clock[0] += 0.04
    timeline._advance()
    assert session.scene.time == pytest.approx(0.34)
    session.set_time(2.49)
    clock[0] += 0.04
    timeline._advance()
    assert session.scene.time == pytest.approx(2.5, abs=0.011)
    session.set_time(2.5)
    timeline._advance()
    assert session.scene.time == 0.0  # again from the start
    session.set_time(1.1)
    timeline.play_button.setChecked(False)
    assert session.scene.time == pytest.approx(1.0) and data.between is False

    from lagoonviz.gui.export_movie import ExportAnimationDialog

    dialog = ExportAnimationDialog(window, session, str(tmp_path), (640, 360))
    settings = dialog.settings()
    assert settings["smooth"] == pytest.approx(0.5) and dialog.every.isHidden()
    assert dialog.summary.text().startswith("5.04 s of video: 126 pictures from 6 outputs")
    assert dialog.speed.words.currentText() == "Slow motion, 2 × slower"
    assert dialog.part.text() == "0 s to 2.5 s" and dialog.notes.isHidden()
    # speed, words and length go together
    dialog.speed.words.setCurrentIndex(dialog.speed.words.findText("Real speed"))
    dialog.speed.words.activated.emit(dialog.speed.words.currentIndex())
    assert dialog.settings()["smooth"] == 1.0 and dialog.length.value() == pytest.approx(2.5)
    dialog.length.setValue(10.0)
    assert dialog.settings()["smooth"] == pytest.approx(0.25, abs=0.002)
    assert dialog.length.value() == pytest.approx(10.0, abs=0.1)
    dialog.speed.setValue(0.3)
    assert dialog.speed.words.currentText() == "Slow motion, 3.33 × slower"
    dialog.by_output.setChecked(True)
    assert dialog.settings()["smooth"] is None and not dialog.every.isHidden()
    assert dialog.speed.isHidden() and dialog.length.isHidden()
    assert dialog.summary.text() == "0.24 s of video: 6 pictures, 12 × the real speed"
    dialog.smooth.setChecked(True)
    dialog.engine.setCurrentIndex(1)  # Cycles films: one picture per output
    assert dialog.settings()["smooth"] is None and dialog.by_output.isChecked()
    assert not dialog.smooth.isEnabled() and "Cycles" in dialog.notes.text()
    dialog.engine.setCurrentIndex(0)  # and back: as chosen before
    assert dialog.settings()["smooth"] == pytest.approx(0.3)

    # the menu of the button: a speed in words, which also switches it on
    timeline.smooth_button.setChecked(False)
    timeline._offer_speeds()
    slow = next(a for a in timeline.speeds.actions() if "4 × slower" in a.text())
    slow.trigger()
    assert timeline.smooth and timeline.speed.value() == 0.25

    timeline.smooth_button.setChecked(False)
    assert data.smooth == 0.0 and not timeline.fps.isHidden()


def test_smooth_playing_of_a_surge(window, tmp_path):
    """Outputs ten minutes apart: at the real speed it stood still."""
    from PySide6.QtWidgets import QDialogButtonBox
    from reef3d_fixtures import make_run

    from lagoonviz.gui.export_movie import ExportAnimationDialog

    run = make_run(tmp_path / "s", solver="SFLOW", frames=20, print_interval=600.0, volume=False)
    window.open_case(run)
    timeline, session = window.timeline, window.session
    assert timeline.speed.value() == 2000.0 and "10 min" in timeline.speed.toolTip()
    timeline.smooth_button.setChecked(True)
    assert "2000 × the real speed" in window.statusBar().currentMessage()
    timeline.play_button.setChecked(True)
    timeline.timer.stop()
    timeline._advance()
    assert session.scene.time == pytest.approx(80.0)
    timeline.play_button.setChecked(False)
    dialog = ExportAnimationDialog(window, session, str(tmp_path), (640, 360))
    export = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
    assert dialog.speed.value() == 2000.0 and export.isEnabled()
    dialog.speed.setValue(1.0)
    assert "too many. 2000 ×" in dialog.summary.text() and not export.isEnabled()
    dialog.by_output.setChecked(True)
    assert export.isEnabled()
    # a speed of one's own stays while the run is the same, and goes with it
    timeline.speed.setValue(500.0)
    timeline.update_range()
    assert timeline.speed.value() == 500.0
    window.open_case(make_run(tmp_path / "w", frames=20, print_interval=0.5, volume=False))
    session.remove_item(next(i.id for i in session.scene if i.kind == "case"))
    timeline.update_range()
    assert timeline.speed.value() == 1.0


def test_what_a_smooth_film_needs_is_said(window, tmp_path):
    """Too few outputs for the waves, a single output: said before, not after."""
    from reef3d_fixtures import make_run

    from lagoonviz.gui.export_movie import ExportAnimationDialog

    run = make_run(tmp_path / "run", frames=6, print_interval=0.5, volume=False)
    with open(run / "ctrl.txt", "a") as ctrl:
        ctrl.write("B 90 1\nB 92 2\nB 93 0.1 1.5\nF 60 2.0\n")
    window.open_case(run)
    timeline = window.timeline
    timeline.smooth_button.setChecked(True)
    assert "3 outputs per wave" in window.statusBar().currentMessage()
    dialog = ExportAnimationDialog(window, window.session, str(tmp_path), (640, 360))
    assert dialog.smooth.isChecked() and "P 30 0.25" in dialog.notes.text()
    dialog.by_output.setChecked(True)
    assert dialog.notes.isHidden()
    # as the last film of the run
    timeline.smooth_button.setChecked(False)
    window.last_film = {"smooth": 0.5, "fps": 30.0, "fit": 1.0}
    again = ExportAnimationDialog(window, window.session, str(tmp_path), (640, 360))
    assert again.settings()["smooth"] == 0.5 and again.settings()["fps"] == 30.0

    session = window.session
    session.remove_item(next(i.id for i in session.scene if i.kind == "case"))
    window.open_case(make_run(tmp_path / "one", frames=1, print_interval=0.5, volume=False))
    assert not timeline.smooth_button.isEnabled()
    assert "only one output" in timeline.smooth_button.toolTip()
    dialog = ExportAnimationDialog(window, session, str(tmp_path), (640, 360))
    assert not dialog.smooth.isEnabled() and dialog.by_output.isChecked()
    assert "only one output" in dialog.notes.text()


def test_playing_never_hangs(window, tmp_path, monkeypatch):
    from reef3d_fixtures import make_run

    from lagoonviz.gui.panels import timeline as panel

    window.open_case(make_run(tmp_path / "run", frames=6, print_interval=0.5))
    session, timeline = window.session, window.timeline
    clock = [100.0]
    monkeypatch.setattr(panel.time, "monotonic", lambda: clock[0])
    # a picture that does not come: said what for, and asked for again by the views
    waits = [True]
    monkeypatch.setattr(timeline, "busy", lambda: waits[0])
    monkeypatch.setattr(timeline, "waits_for", lambda: "Free surface")
    timeline.play_button.setChecked(True)
    timeline._tick()
    window.statusBar().clearMessage()
    clock[0] += 1.0
    timeline._tick()
    assert window.statusBar().currentMessage() == ""
    clock[0] += 1.5
    timeline._tick()
    assert "waits for: Free surface" in window.statusBar().currentMessage()
    assert timeline.timer.isActive()
    waits[0] = False
    # an error in smooth playing: on without it
    timeline.smooth_button.setChecked(True)

    def broken(*_):
        raise RuntimeError("broken")

    monkeypatch.setattr(timeline, "_advance_smoothly", broken)
    timeline._tick()
    assert not timeline.smooth_button.isChecked() and timeline.play_button.isChecked()
    assert timeline.timer.isActive()
    before = session.scene.time
    clock[0] += 1.0
    timeline._tick()
    assert session.scene.time == pytest.approx(before + 0.5)
    # errors at every picture: it stops and says so
    monkeypatch.setattr(timeline, "_advance", broken)
    for _ in range(panel.MOST_ERRORS):
        clock[0] += 1.0
        timeline._tick()
    assert not timeline.play_button.isChecked()
    assert "stopped" in window.statusBar().currentMessage()


def test_timeline_starts_where_the_shown_run_has_data(window, tmp_path):
    import os
    import time

    from reef3d_fixtures import make_run

    # 28 outputs left from the long run, 2 from a restart (< 10 %): the long run shows
    run = make_run(tmp_path / "restarted", frames=30, volume=False)
    folder = run / "REEF3D_NHFLOW_VTP_FSF"
    now = time.time()
    for path in folder.iterdir():
        step = int(path.name.split("-")[3][:8])
        stamp = now + step if step < 2 else now - 3600 + step
        os.utime(path, (stamp, stamp))
    window.open_case(folder)
    timeline = window.timeline
    assert timeline.first_frame == 2 and timeline.slider.minimum() == 2
    timeline.go_to_frame(0)
    assert window.session.scene.time == 2.0
    timeline.go_to_frame(timeline.n_frames - 1)
    timeline._advance()  # wraps to the first frame with data, not to 0
    assert window.session.scene.time == 2.0


def test_export_dialog_and_overlay(window, reef3d_run):
    import numpy as np

    from lagoonviz.gui.export_movie import ExportAnimationDialog, make_overlay, movie_folder

    window.open_case(reef3d_run)
    assert movie_folder(window.session) == reef3d_run  # next to the case, if writable
    dialog = ExportAnimationDialog(window, window.session, str(reef3d_run), (640, 360))
    settings = dialog.settings()
    assert settings["size"] == (1920, 1080) and (settings["start"], settings["end"]) == (0, 2)
    assert settings["path"].endswith(".mp4")
    # the film has the 3D view's shape by default, so it frames what the view shows
    square = ExportAnimationDialog(window, window.session, str(reef3d_run), (800, 600))
    assert square.settings()["size"] == (1920, 1440)
    image = np.full((180, 320, 4), 255, np.uint8)
    drawn = make_overlay(window.session)(image.copy(), 1.0)
    assert drawn.shape == image.shape and (drawn != 255).any()  # time and colour bar


def test_export_dialog_path_traced(window, reef3d_run, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QDialogButtonBox

    from lagoonviz.gui.export_movie import ExportAnimationDialog
    from lagoonviz.render import pathtrace

    window.open_case(reef3d_run)
    monkeypatch.setattr(pathtrace, "find_blender", lambda: None)
    dialog = ExportAnimationDialog(window, window.session, str(reef3d_run), (640, 360))
    export = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
    assert dialog.settings()["engine"] == "pygfx" and dialog.cycles_row.isHidden()
    dialog.engine.setCurrentIndex(1)
    assert not dialog.cycles_row.isHidden() and not dialog.overlay.isEnabled()
    assert not export.isEnabled() and "not found" in dialog.blender_label.text()
    settings = dialog.settings()
    assert settings["engine"] == "cycles" and settings["samples"] == 64
    assert settings["overlay"] is False  # Cycles films show the scene alone
    assert settings["foam"] == "medium"  # white water: medium unless chosen otherwise
    dialog.foam.setCurrentIndex(dialog.foam.findData("none"))
    assert dialog.settings()["foam"] == "none"
    blender = tmp_path / "blender"
    blender.write_text("")
    monkeypatch.setattr(pathtrace, "find_blender", lambda: str(blender))
    found = ExportAnimationDialog(window, window.session, str(reef3d_run), (640, 360))
    found.engine.setCurrentIndex(1)
    assert found.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).isEnabled()
    found.engine.setCurrentIndex(0)
    assert found.overlay.isEnabled()


def test_profiles_panel_shows_wave_profiles(window, tmp_path):
    from reef3d_fixtures import make_run

    run = make_run(
        tmp_path / "fnpf", solver="FNPF", frames=6, volume=False, print_interval=0.5, profiles=True
    )
    window.open_case(run)
    show_plots(window.session)  # (they open switched off)
    item = next(i for i in window.session.scene if i.kind == "profile")
    assert window.profiles.row_ids == [item.id]
    window.session.set_time(1.0)
    window.profiles.resize(500, 200)
    window.profiles.grab()  # paints lines, dashed theory and legend
    window.session.set_visible(item.id, False)
    assert window.profiles.row_ids == []
    window.profiles.grab()  # the hint


def test_compare_two_cases_side_by_side(window, tmp_path):
    from reef3d_fixtures import make_run

    first = window.open_case(make_run(tmp_path / "a", frames=3, volume=False))
    second = window.open_case(make_run(tmp_path / "b", solver="FNPF", frames=3, volume=False))
    window.toggle_compare(True)
    assert window.act_compare.isChecked() and not window.viewport2.isHidden()
    assert window.viewport.case_filter == first and window.viewport2.case_filter == second
    window.viewport2.set_case_filter("")
    assert window.viewport2.case_filter == ""
    window.screenshot()  # both views pasted in
    window.toggle_compare(False)
    assert window.viewport2.isHidden() and window.viewport.case_filter == ""


def test_reload_follows_a_running_simulation(window, tmp_path):
    import os
    import shutil

    from reef3d_fixtures import make_run

    full = make_run(tmp_path / "full", frames=5, volume=False)
    running = tmp_path / "running"
    shutil.copytree(full, running)
    folders = [running / "REEF3D_NHFLOW_VTP_FSF", running / "REEF3D_NHFLOW_VTP_BED"]
    for folder in folders:
        for path in folder.glob("*0000000[34]*"):
            path.unlink()
    window.open_case(running)
    timeline = window.timeline
    assert timeline.n_frames == 3
    timeline.go_to_frame(2)  # at the end
    window.set_follow(True)
    for folder in folders:
        for path in (full / folder.name).glob("*0000000[34]*"):
            shutil.copy(path, folder)
        os.utime(folder, (os.path.getmtime(folder) + 5,) * 2)
    window._check_for_new_output()  # what the follow timer does
    assert timeline.n_frames == 5
    assert timeline.frame_of(window.session.scene.time) == 4  # followed to the new end
    window.set_follow(False)
    window.act_reload.trigger()  # nothing new: stays
    assert timeline.n_frames == 5


def test_full_screen_viewer_shows_only_the_view_and_the_player(window):
    window.show()
    window.act_full_screen.trigger()
    assert window.full_screen and window.act_full_screen.isChecked()
    shown = [name for name, dock in window.docks.items() if not dock.isHidden()]
    assert shown == ["timeline"] and window.toolbar.isHidden()
    assert not window.timeline.exit_full_screen.isHidden()
    player = window.docks["timeline"]
    assert player.maximumHeight() <= window.timeline.sizeHint().height()  # no more room
    window.act_leave_full_screen.trigger()  # Esc
    assert player.maximumHeight() > 10000
    assert window.timeline.exit_full_screen.isHidden()
    window.act_full_screen.trigger()
    window.timeline.exit_full_screen.click()  # the button does the same
    assert not window.full_screen
    assert not window.full_screen and not window.toolbar.isHidden()
    for name in ("scene", "properties", "timeline"):
        assert not window.docks[name].isHidden(), name
    for name in ("plots", "console"):  # hidden before: hidden after
        assert window.docks[name].isHidden(), name


def test_properties_show_the_automatic_range(window, reef3d_run):
    window.open_case(reef3d_run)
    window.scene_tree.select("free_surface-1")
    low, high = window.properties.editors["vmin"], window.properties.editors["vmax"]
    assert low.isEnabled() and high.isEnabled()  # editable: typing fixes the range
    shown = window.session.data.automatic_range("free_surface-1")
    assert (low.value(), high.value()) == pytest.approx(shown, abs=1e-3)
    window.properties.editors["auto_range"].setChecked(False)
    assert low.isEnabled() and window.session.scene.get("free_surface-1").properties[
        "vmax"
    ] == pytest.approx(shown[1], rel=1e-5)


def test_the_automatic_range_follows_the_frame(window, reef3d_run):
    """Bug: the automatic range was found once and kept; it is fitted to every frame."""
    window.open_case(reef3d_run)
    window.scene_tree.select("free_surface-1")
    low, high = window.properties.editors["vmin"], window.properties.editors["vmax"]
    first = window.session.data.automatic_range("free_surface-1")
    window.session.set_time(2)
    window.session.data.load("free_surface-1")  # read, as the view does
    window.properties.frame_shown("free_surface-1")  # and drawn
    later = window.session.data.automatic_range("free_surface-1")
    assert later != pytest.approx(first)
    assert (low.value(), high.value()) == pytest.approx(later, rel=1e-5)


def test_typing_a_range_bound_fixes_the_range(window, reef3d_run):
    """Bug: range min and max could not be changed while the range was automatic."""
    window.open_case(reef3d_run)
    window.scene_tree.select("free_surface-1")
    shown = window.session.data.automatic_range("free_surface-1")
    window.properties.editors["vmin"].setValue(-0.5)  # as typed and Return
    props = window.session.scene.get("free_surface-1").properties
    assert props["auto_range"] is False and props["vmin"] == -0.5
    assert props["vmax"] == pytest.approx(shown[1], abs=1e-3)  # the other bound stays
    assert not window.properties.editors["auto_range"].isChecked()
    window.properties.editors["vmax"].setValue(0.75)
    props = window.session.scene.get("free_surface-1").properties
    assert (props["vmin"], props["vmax"]) == (-0.5, 0.75)
    shown_now = window.session.data.display(
        "free_surface-1", window.session.data.load("free_surface-1")
    )
    assert (shown_now.vmin, shown_now.vmax) == (-0.5, 0.75)


def test_range_boxes_keep_tiny_values(window, reef3d_run):
    """Bug: the range of k, epsilon and the eddy viscosity of a free surface (1e-10 to
    1e-4) showed as 0.000 to 0.000, and typing or fitting it set 0 to 0."""
    window.open_case(reef3d_run)
    window.scene_tree.select("free_surface-1")
    low, high = window.properties.editors["vmin"], window.properties.editors["vmax"]
    window.session.set_properties("free_surface-1", auto_range=False, vmin=4.2e-10, vmax=1.15e-6)
    assert (low.value(), high.value()) == (4.2e-10, 1.15e-6)
    assert (low.text(), high.text()) == ("4.2e-10", "1.15e-06")
    assert high.singleStep() == pytest.approx(1e-7)  # a tenth of the range's magnitude
    high.lineEdit().setText("2.5e-6")
    high.interpretText()
    assert window.session.scene.get("free_surface-1").properties["vmax"] == 2.5e-6
    window.session.set_property("free_surface-1", "auto_range", True)
    shown = window.session.data.automatic_range("free_surface-1")
    assert (low.value(), high.value()) == pytest.approx(shown, rel=1e-5)


def test_the_run_monitor(window, reef3d_run):
    """A tab beside the plots: how the latest run of the case is going."""
    assert "run" in window.docks
    window.open_case(reef3d_run)
    panel = window.run_monitor
    panel.poll()
    assert "no run" in panel.state.text()  # the fixture has no run log
    panel.follow_box.setChecked(True)  # File → Follow running simulation
    assert window.act_follow.isChecked()
    window.set_follow(False)
    assert not panel.follow_box.isChecked()


def test_clean_up_case_folder(window, reef3d_run):
    """File → Clean up case folder: earlier stores come ticked, and are archived."""
    earlier = reef3d_run / "REEF3D_NHFLOW-20261016T212950Z-f289.lagoon-earlier"
    earlier.mkdir()
    (earlier / "zarr.json").write_text("{}")
    window.open_case(reef3d_run)
    dialog = window.clean_up_case(show=False)
    assert [g.kind for g in dialog.ticked()] == ["earlier store"]
    target = dialog.archive_ticked()
    assert (target / earlier.name / "zarr.json").is_file() and not earlier.exists()
    assert "Moved 1 group" in dialog.done_text


def test_measured_data_on_the_plots(window, tmp_path):
    """A time series item's Measured file: dashed lines in the Plots panel."""
    import numpy as np
    from reef3d_fixtures import GAUGES, gauge_eta, make_run

    root = make_run(tmp_path / "flume", frames=3, print_interval=1.0, series=True)
    t = np.linspace(0.0, 2.0, 101)
    rows = []
    for tk in t:
        values = [gauge_eta(x, np.array([tk]))[0] for x, _ in GAUGES]
        rows.append(" ".join(f"{v:.5g}" for v in (tk, *values)))
    (root / "measured.dat").write_text("t P1 P2 P3\n" + "\n".join(rows) + "\n")
    window.open_case(root)
    show_plots(window.session)  # (they open switched off)
    gauges = next(i.id for i in window.session.scene if "wsf" in str(i.properties.get("source")))
    window.scene_tree.select(gauges)
    assert isinstance(window.properties.editors["measured"], QLineEdit)
    window.session.set_property(gauges, "measured", "measured.dat")
    window.plots.refresh()
    lines = dict(window.plots.shown_rows())[gauges]
    assert sum(bool(t.measured_for) for t in lines) == 3
    window.plots.grab()  # draws the comparison without failing


def test_wave_analysis_window(window, tmp_path):
    """View → Wave analysis: spectra and wave parameters of the gauges ticked."""
    from reef3d_fixtures import make_run

    root = make_run(tmp_path / "flume", frames=3, print_interval=1.0, series=True)
    window.open_case(root)
    show_plots(window.session)  # (they open switched off)
    dialog = window.open_wave_analysis()
    assert dialog.checked()  # the gauges ticked
    dialog.compute()
    assert dialog.spectra_table.rowCount() == len(dialog.checked())
    text = dialog.copy_table()
    assert text.startswith("line\tHm0")
    path = dialog.save_figure(str(tmp_path / "spectra.pdf"))
    assert path and (tmp_path / "spectra.pdf").is_file()
    dialog.tabs.setCurrentIndex(1)  # reflection: computed or a message, never a failure
    dialog.tabs.setCurrentIndex(2)


def test_convert_to_lagoon_format(window, reef3d_run, qtbot):
    """File > Convert to LAGOON format writes the store next to the output and the
    case then reads it."""
    from lagoonviz.core.data.lagoon import StoreDataset

    window.open_case(reef3d_run)
    job = window.convert_case(ask=False)
    qtbot.waitUntil(
        lambda: job.finished and not window._convert_job.thread.is_alive(), timeout=10000
    )
    qtbot.wait(300)  # the poll timer reloads the case
    assert job.error is None, job.error
    assert (reef3d_run / "REEF3D_NHFLOW.lagoon" / "zarr.json").is_file()
    case = window.session.data.case("case-1")
    assert isinstance(case.datasets["nhflow_free_surface"], StoreDataset)
    assert "smaller" in window.statusBar().currentMessage()


def test_export_figure(window, tmp_path, qtbot):
    """File > Export figure: the plots and the wave profiles as paper figures."""
    pytest.importorskip("matplotlib")
    from reef3d_fixtures import make_run

    from lagoonviz.gui.export_figure import available_contents, make_figure
    from lagoonviz.render.figure import save_figure

    run = make_run(tmp_path / "run", frames=4, print_interval=0.5, series=True, profiles=True)
    window.open_case(run)
    show_plots(window.session)  # (they open switched off)
    window.session.set_time(1.0)
    window.plots.refresh()
    keys = [key for key, _ in available_contents(window.session, bool(window.plots.shown_rows()))]
    assert keys[:4] == ["series", "spectra", "validation", "profiles"]
    settings = {
        "width_mm": 90.0,
        "height_mm": None,
        "font_size": 8.0,
        "font_family": "sans-serif",
        "dpi": 150,
        "usetex": False,
        "title": "",
    }
    for content in ("series", "spectra", "profiles"):
        figure, spec = make_figure(window, {**settings, "content": content})
        path = save_figure(figure, tmp_path / f"{content}.pdf", spec)
        assert path.stat().st_size > 1000
    # a plotted gauge against a "measured" file (here: the same gauge, written out)
    trace = window.plots.shown_rows()[0][1][0]
    lab = tmp_path / "lab.txt"
    lab.write_text(
        "time WG1\n" + "".join(f"{t} {v}\n" for t, v in zip(trace.time, trace.values, strict=True))
    )
    figure, spec = make_figure(
        window,
        {
            **settings,
            "content": "validation",
            "style": "Journal (serif)",
            "font_family": None,  # the style's
            "line": (0, 0),
            "measured": str(lab),
            "measured_column": "WG1",
        },
    )
    assert figure.comparison.rmse < 1e-6 and spec.font_family == "serif"
    # the dialog: choosing a style sets its font (which can then still be changed)
    from lagoonviz.gui.export_figure import ExportFigureDialog

    dialog = ExportFigureDialog(window, available_contents(window.session, True), str(tmp_path))
    qtbot.addWidget(dialog)
    dialog.style.setCurrentText("Journal (serif)")
    assert dialog.settings()["font_family"] == "serif"
    dialog.style.setCurrentText("REEF3D")
    assert dialog.settings()["font_family"] == "sans-serif"
    # File > Export script makes the figure again
    from lagoonviz.gui.export_figure import record_figure

    validation = {
        **settings,
        "content": "validation",
        "style": "Journal (serif)",
        "line": (0, 0),
        "measured": str(lab),
        "measured_column": "WG1",
    }
    record_figure(window, validation, tmp_path / "validation.pdf")
    script = window.session.to_script()
    assert "File > Export figure: validation" in script and f"t.name == {trace.name!r}" in script
    namespace = {"__name__": "__main__"}
    exec(compile(script, "<script>", "exec"), namespace)
    assert (tmp_path / "validation.pdf").stat().st_size > 1000
    assert window.act_export_figure.shortcut().toString() == "Ctrl+Shift+P"


def test_figure_editor(window, tmp_path, qtbot):
    """File > Figure editor: lines dropped onto panels, a live preview, templates."""
    pytest.importorskip("matplotlib")
    from reef3d_fixtures import make_run

    from lagoonviz.core.figure_template import FigureTemplate, Line
    from lagoonviz.gui.figure_editor import MIME, _decode, _encode

    run = make_run(tmp_path / "run", frames=4, print_interval=0.5, series=True)
    window.open_case(run)
    show_plots(window.session)  # (they open switched off)
    editor = window.open_figure_editor()
    qtbot.addWidget(editor)
    assert window.open_figure_editor() is editor  # one per window
    # what can be drawn: the case's time-series files and their columns
    top = editor.sources.topLevelItem(0)
    assert top is not None and top.childCount() > 0
    line = top.child(0).data(0, Qt.UserRole)
    assert isinstance(line, Line)
    assert _decode(_encode(line)) == line
    assert editor.sources.mimeData([top.child(0)]).hasFormat(MIME)
    # a line onto empty space: a new time panel; another onto that panel
    editor.add_line(Line(line.source, line.column))
    editor.add_line(Line(line.source, line.column, label="again", linestyle="--"), 0)
    assert len(editor.template.panels) == 1 and len(editor.template.panels[0].lines) == 2
    assert editor.settings_stack.currentWidget() is editor.line_form
    assert editor.label_box.text() == "again"
    # a spectrum panel, moved up, then removed
    editor.add_panel("spectrum")
    editor.add_line(Line(line.source, line.column), 1)
    editor.tree.setCurrentItem(editor.tree.topLevelItem(1))
    editor.move_selected(-1)
    assert editor.template.panels[0].kind == "spectrum"
    editor.remove_selected()
    assert [p.kind for p in editor.template.panels] == ["time"]
    # the panel's settings change the template
    editor.tree.setCurrentItem(editor.tree.topLevelItem(0))
    editor.ymax_box.setText("0.5")
    editor.ymax_box.editingFinished.emit()
    assert editor.template.panels[0].ymax == 0.5
    # the preview, drawn after the edits settle
    editor.draw_preview()
    assert not editor.preview.pixmap().isNull()
    assert editor.problems.text() == ""
    # a template round trip and the figure written
    saved = editor.save_template(str(tmp_path / "gauge"))
    assert saved.endswith(".lagoonfig")
    editor.template = FigureTemplate()
    editor.open_template(saved)
    assert len(editor.template.panels[0].lines) == 2
    assert editor.template.panels[0].lines[1].label == "again"
    written = editor.export(str(tmp_path / "gauge.pdf"))
    assert Path(written).stat().st_size > 1000
    assert "File > Figure editor: export" in window.session.to_script()


def test_figure_editor_paper_figure(window, tmp_path, qtbot):
    """The figure editor: wave profiles and a 3D view next to a gauge, in two columns,
    lettered, with a note."""
    pytest.importorskip("matplotlib")
    from reef3d_fixtures import make_run

    from lagoonviz.core.figure_template import FigureTemplate, Line

    run = make_run(
        tmp_path / "fnpf", solver="FNPF", frames=4, print_interval=0.5, series=True, profiles=True
    )
    window.open_case(run)
    show_plots(window.session)  # (they open switched off)
    window.session.set_time(1.0)
    editor = window.open_figure_editor()
    qtbot.addWidget(editor)
    # the wave profiles are in the list, with FNPF's wave theory
    names = [
        editor.sources.topLevelItem(i).text(0) for i in range(editor.sources.topLevelItemCount())
    ]
    assert "Free surface lines" in names
    profiles = editor.sources.topLevelItem(names.index("Free surface lines"))
    first = profiles.child(0).data(0, Qt.UserRole)
    theory = profiles.child(1).data(0, Qt.UserRole)
    assert first.data == "profile" and theory.theory and theory.linestyle == "--"
    # a gauge, then a profile line onto it: the profile gets a panel of its own
    gauges = editor.sources.topLevelItem(0).child(0).data(0, Qt.UserRole)
    editor.add_line(Line(gauges.source, gauges.column))
    editor.add_line(Line(first.source, first.column, data="profile"), 0)
    editor.add_line(Line(theory.source, theory.column, data="profile", linestyle="--"), 1)
    assert [p.kind for p in editor.template.panels] == ["time", "profile"]
    assert len(editor.template.panels[1].lines) == 2
    # a 3D view panel, taking the view as it is now; only its settings show
    index = editor.add_panel("view")
    editor.tree.setCurrentItem(editor.tree.topLevelItem(index))
    assert editor.panel_layout.isRowVisible(editor.take_view_button)
    assert not editor.panel_layout.isRowVisible(editor.ymin_box)
    window.session.set_time(1.5)
    editor.take_view()
    view = editor.template.panels[index]
    assert view.time == 1.5 and view.view == "camera"
    window.session.set_time(1.0)
    # the view over both columns, a note on the profile, letters
    editor.span_box.setValue(2)
    assert view.span == 2
    editor.tree.setCurrentItem(editor.tree.topLevelItem(1))
    assert editor.panel_layout.isRowVisible(editor.moment_box)
    assert editor.start_box.suffix() == " m"
    editor.notes_box.setPlainText("0.5, 0.9: $\\lambda$ = 4 m")
    assert editor.template.panels[1].notes[0].x == 0.5
    editor.tree.setCurrentItem(None)
    editor.columns_box.setValue(2)
    editor.letters_box.setChecked(True)
    assert editor.template.columns == 2 and editor.template.letters
    editor.draw_preview()
    assert not editor.preview.pixmap().isNull()
    written = editor.export(str(tmp_path / "paper.pdf"))
    assert Path(written).stat().st_size > 2000
    saved = editor.save_template(str(tmp_path / "paper"))
    assert FigureTemplate.load(saved).panels[2].kind == "view"


def test_memory_use_from_the_view_menu(window):
    from lagoonviz.core import memory

    before = memory.mode()
    try:
        window.memory_actions["low memory"].trigger()
        assert memory.mode() == "low memory" and window.loader.workers == 2
        assert window.memory_actions["low memory"].isChecked()
        assert not window.memory_actions["balanced"].isChecked()
        assert window.settings.value("performance/memory") == "low memory"
        assert window.session.data.cache.max_bytes == 256 << 20
    finally:
        window.set_memory_use(before)


def test_a_performance_report(window, tmp_path, qtbot):
    window.toggle_profile(True)
    assert window.act_profile.isChecked() and window.profiler.running
    qtbot.wait(200)
    saved = window.toggle_profile(False, path=tmp_path / "report.txt")
    text = (tmp_path / "report.txt").read_text()
    assert saved and "=== thread window" in text and "idle" in text
    assert window.profiler is None and not window.act_profile.isChecked()


def _turn_wheel(widget, notches=-1):
    """The wheel over a widget as the window system reports it: to the window, so Qt
    finds the widget and gives it the focus if its focus policy says so."""
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    top = widget.window()
    at = QPointF(widget.mapTo(top, widget.rect().center()))
    QTest.wheelEvent(top.windowHandle(), at, QPoint(0, 120 * notches))
    QApplication.processEvents()


def test_the_wheel_scrolls_the_panel_not_its_fields(qtbot):
    """Over a number box or a choice list in a scrolled panel the wheel scrolls the
    panel (unless the field has the focus); outside one the field keeps it."""
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QScrollArea,
        QSlider,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )

    from lagoonviz.gui import wheel_guard

    wheel_guard.install()
    for kind in ("number", "choice"):
        area = QScrollArea()
        inner = QWidget()
        column = QVBoxLayout(inner)
        first = QLineEdit()
        column.addWidget(first)
        if kind == "number":
            field = QSpinBox()
            field.setRange(0, 100)
            field.setValue(50)
        else:
            field = QComboBox()
            field.addItems([str(n) for n in range(100)])
            field.setCurrentIndex(50)
        value = field.value if kind == "number" else field.currentIndex
        column.addWidget(field)
        for _ in range(40):
            column.addWidget(QSpinBox())
        area.setWidget(inner)
        area.setWidgetResizable(True)
        area.resize(200, 150)
        qtbot.addWidget(area)
        area.show()
        qtbot.waitExposed(area)
        first.setFocus()
        QApplication.processEvents()
        assert wheel_guard.guarded(field) and not wheel_guard.guarded(area.verticalScrollBar())
        _turn_wheel(field)
        assert value() == 50 and not field.hasFocus(), kind
        assert area.verticalScrollBar().value() > 0, kind  # the panel scrolled instead
        area.verticalScrollBar().setValue(0)
        field.setFocus()  # clicked into: the wheel is the field's
        qtbot.waitUntil(field.hasFocus, timeout=1000)
        assert not wheel_guard.guarded(field)
        _turn_wheel(field)
        assert value() != 50, kind
    outside = QSlider()
    outside.setRange(0, 100)
    outside.setValue(50)
    qtbot.addWidget(outside)
    outside.show()
    qtbot.waitExposed(outside)
    assert not wheel_guard.guarded(outside)
    _turn_wheel(outside)  # not in a panel: as before
    assert outside.value() != 50


def test_the_wheel_over_the_properties_changes_nothing(window, reef3d_run, qtbot):
    """Scrolling down the Properties: no value or choice the mouse passes is changed."""
    from PySide6.QtWidgets import QAbstractSlider, QAbstractSpinBox, QApplication, QComboBox

    window.resize(1200, 700)
    window.open_case(reef3d_run)
    window.scene_tree.select("free_surface-1")
    window.scene_tree.tree.setFocus()
    QApplication.processEvents()
    before = dict(window.session.scene.get("free_surface-1").properties)
    fields = [
        f
        for f in window.properties.editors.values()
        if isinstance(f, (QAbstractSpinBox, QComboBox, QAbstractSlider))
        and not f.visibleRegion().isEmpty()
    ]
    assert len(fields) >= 3
    for field in fields:
        if not field.visibleRegion().isEmpty():  # (scrolled away by now)
            _turn_wheel(field)
    assert window.session.scene.get("free_surface-1").properties == before


def test_frame_and_fit_range_shortcuts(window, reef3d_run):
    """Cmd/Ctrl + left/right: one output back or forth; Cmd/Ctrl + F: the selected
    item's colour range fitted to the frame shown."""
    from PySide6.QtGui import QKeySequence

    window.open_case(reef3d_run)
    assert window.act_previous_frame.shortcut() == QKeySequence("Ctrl+Left")
    assert window.act_next_frame.shortcut() == QKeySequence("Ctrl+Right")
    assert window.act_fit_range.shortcut() == QKeySequence("Ctrl+F")
    timeline = window.timeline
    timeline.go_to_frame(1)
    window.act_next_frame.trigger()
    assert timeline.frame_of(window.session.scene.time) == 2
    window.act_previous_frame.trigger()
    window.act_previous_frame.trigger()
    assert timeline.frame_of(window.session.scene.time) == 0
    window.act_previous_frame.trigger()  # not before the first
    assert timeline.frame_of(window.session.scene.time) == 0
    # nothing coloured selected: said so, nothing changed
    window.scene_tree.tree.setCurrentItem(None)
    window.act_fit_range.trigger()
    assert "Select an item" in window.statusBar().currentMessage()
    window.scene_tree.select("free_surface-1")
    window.properties.editors["variable"].setCurrentText("eta")
    window.act_fit_range.trigger()
    props = window.session.scene.get("free_surface-1").properties
    assert props["auto_range"] is False and props["vmin"] < props["vmax"]
    assert "Colour range" in window.statusBar().currentMessage()


def test_the_2d_plots(window, tmp_path, qtbot):
    """View > 2D plots: the figure editor fills the window (the panels make way and
    come back); tables, columns from expressions, x-y panels with fits, live update,
    the figure kept for the next start."""
    pytest.importorskip("matplotlib")
    from reef3d_fixtures import make_run

    from lagoonviz.core.figure_template import Line

    run = make_run(tmp_path / "run", frames=4, print_interval=0.5, series=True)
    window.open_case(run)
    show_plots(window.session)  # (they open switched off)
    window.docks["console"].hide()
    window.act_mode_plots.trigger()
    editor = window.plots_editor
    assert window.plots_mode and window.central.currentWidget() is editor
    assert window.act_mode_plots.isChecked() and not window.act_mode_results.isChecked()
    assert {n for n, d in window.docks.items() if not d.isHidden()} == {"timeline"}
    assert window.open_figure_editor() is editor  # File > Figure editor: the same page
    editor.reject()  # Esc does not close the page
    assert editor.isVisible()

    # a data file as a table; a column from an expression; on the clipboard
    data = tmp_path / "flume.dat"
    data.write_text(
        "H [m]\tT [s]\tKr [-]\n0.05\t1.0\t0.10\n0.10\t1.2\t0.18\n0.15\t1.4\t0.27\n0.20\t1.6\t0.35\n"
    )
    assert editor.add_table("file", source=f"file:{data}", name="flume") == "flume"
    assert editor.data_table_box.currentData() == "flume"
    assert (editor.data_view.columnCount(), editor.data_view.rowCount()) == (3, 4)
    assert editor.add_column("H2", "H**2")
    assert editor.template.tables[0]["formulas"] == {"H2": "H**2"}
    assert editor.data_view.columnCount() == 4
    assert editor.copy_data().splitlines()[0].split("\t") == ["H", "T", "Kr", "H2"]
    assert not editor.add_column("bad", "nonsense + 1")  # not computed: said so
    assert "bad" in editor.data_info.text()
    editor.template.tables[0]["formulas"].pop("bad")
    # the table's columns are sources; one onto the figure makes an x-y panel
    names = [
        editor.sources.topLevelItem(i).text(0) for i in range(editor.sources.topLevelItemCount())
    ]
    top = editor.sources.topLevelItem(names.index("flume (table)"))
    kr = next(
        top.child(i) for i in range(top.childCount()) if top.child(i).text(0).startswith("Kr")
    )
    line = kr.data(0, Qt.UserRole)
    assert line.table == "flume" and line.x == "H"
    editor.add_line(line)
    assert [p.kind for p in editor.template.panels] == ["xy"]
    assert editor.panel_layout is not None and editor.line_layout.isRowVisible(editor.fit_box)
    editor.plot_box.setCurrentIndex(editor.plot_box.findData("scatter"))
    editor.fit_box.setCurrentIndex(editor.fit_box.findData("linear"))
    editor.x_box.setCurrentIndex(editor.x_box.findData("T"))
    drawn = editor.template.panels[0].lines[0]
    assert (drawn.plot, drawn.fit, drawn.x) == ("scatter", "linear", "T")
    editor.tree.setCurrentItem(editor.tree.topLevelItem(0))
    assert editor.panel_layout.isRowVisible(editor.logx_box)
    assert not editor.panel_layout.isRowVisible(editor.start_box)
    editor.xlabel_box.setText("$T$ [s]")
    editor.xlabel_box.editingFinished.emit()
    assert editor.template.panels[0].xlabel == "$T$ [s]"
    editor.draw_preview()
    assert not editor.preview.pixmap().isNull() and editor.problems.text() == ""
    # a time series as a table too
    key = next(iter(window.session.data.case("case-1").series))
    assert editor.add_table("series", source=f"series:{key}", name="gauges")
    assert editor._tables["gauges"].rows > 0
    # live: the file changes, the figure follows
    editor.live_box.setChecked(True)
    assert editor._live.isActive() and not editor._check_live()
    import os

    data.write_text(data.read_text() + "0.25\t1.8\t0.44\n")
    stat = data.stat()
    os.utime(data, (stat.st_atime, stat.st_mtime + 5))
    assert editor._check_live() and editor._tables["flume"].rows == 5
    editor.live_box.setChecked(False)
    # free surface lines follow the timeline in the plots; x-y panels do not
    assert not editor.time_changed()
    editor.add_panel("profile")
    editor.template.panels[-1].lines.append(Line("x", "eta", data="profile"))
    assert editor.time_changed()
    editor.remove_selected()

    # a case opened in the plots: what it wrote is in the list
    def sources():
        return [
            editor.sources.topLevelItem(i).text(0)
            for i in range(editor.sources.topLevelItemCount())
        ]

    assert "Free surface lines" not in sources()
    window.open_case(
        make_run(tmp_path / "fnpf", solver="FNPF", frames=2, print_interval=0.5, profiles=True)
    )
    assert "Free surface lines" in sources()

    # back to the results: the panels as they were; the figure kept for next time
    window.act_mode_results.trigger()
    assert not window.plots_mode and window.central.currentWidget() is window.viewports
    shown = {n for n, d in window.docks.items() if not d.isHidden()}
    assert "console" not in shown and {"scene", "properties", "timeline"} <= shown
    assert window.act_mode_results.isChecked()
    second = MainWindow(Session(), settings=window.settings)
    second.ask_before_discard = False
    qtbot.addWidget(second)
    kept = second.show_plots()
    assert [p.kind for p in kept.template.panels] == ["xy"]
    assert kept.template.tables[0]["name"] == "flume"
    # New: an empty figure, the tables stay
    kept.new_figure()
    assert kept.template.panels == [] and len(kept.template.tables) == 2


def test_full_screen_from_the_2d_plots(window):
    pytest.importorskip("matplotlib")
    window.show_plots()
    window.toggle_full_screen(True)
    assert not window.plots_mode and window.full_screen
    window.toggle_full_screen(False)
    assert window.act_mode_results.isChecked()


def test_the_side_panels_narrow_freely(window):
    """Properties and the Set-up panel (tabbed together) can be made narrower than
    their content needs: it scrolls sideways instead of stopping the splitter."""
    for key in ("properties", "setup", "scene"):
        dock = window.docks[key]
        assert dock.minimumSizeHint().width() < 200, key
    assert window.setup_panel.tabs.usesScrollButtons()
    assert window.docks["properties"].widget().widget() is window.properties


def test_the_season_is_chosen_from_a_list(window):
    window.set_viewport_look("sea")
    dialog, scene = window.show_sea_dialog(), window.session.scene
    box = dialog.choices["season"]
    assert [box.itemData(k) for k in range(box.count())] == ["summer", "autumn", "winter"]
    box.setCurrentIndex(2)
    assert scene.sea_look["season"] == "winter"
    window.session.set_sea_look(season="autumn")
    assert box.currentData() == "autumn"
    dialog.own.click()
    assert box.currentData() == "summer" and "season" not in scene.sea_look


def test_shots_are_suggested_and_filmed(window, reef3d_run, monkeypatch):
    window.open_case(reef3d_run)
    films = []
    monkeypatch.setattr(window, "export_animation", lambda: films.append(True) or "film.mp4")
    dialog = window.show_shots_dialog()
    dialog.buttons["suggest"].click()
    shots = window.session.scene.shots
    assert len(shots) >= 3 and dialog.table.rowCount() == len(shots)
    assert shots[0]["name"] == "Overview"
    from PySide6.QtWidgets import QMessageBox

    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a) or QMessageBox.No)
    assert window.one_click_film() is None and not films and asked
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.Yes)
    assert window.one_click_film() == "film.mp4" and films
