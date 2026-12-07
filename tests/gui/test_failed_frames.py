# Architect: Hans Bihs
"""Playing goes on with what it has: a frame that cannot be read is noted and not
waited for (it used to stall playback for ever)."""

import pytest
from reef3d_fixtures import make_run

from lagoonviz.core import Session


@pytest.fixture
def session(tmp_path):
    run = make_run(tmp_path / "moored", frames=4, volume=False, objects=True)
    session = Session()
    session.open_case(run)
    return session


def test_a_frame_that_fails_is_noted_and_skipped(session, monkeypatch):
    from lagoonviz.gui.panels.timeline import _ready_count

    data = session.data
    item = next(i.id for i in session.scene if i.kind == "mooring")
    dataset = data.dataset(item)
    times = data.dataset_times(dataset)

    def broken(*args, **kwargs):
        raise ValueError("cannot reshape array of size 567 into shape (2)")

    monkeypatch.setattr(type(dataset), "_read_plain", broken)
    key = data.frame_key(item, float(times[1]))
    with pytest.raises(ValueError):
        data.load_key(key)
    assert data.frame_failed(key) and "reshape" in data.failed[key]
    # the frames after it are counted as ready, failed or not (playing goes on)
    for t in times[2:]:
        with pytest.raises(ValueError):
            data.load_key(data.frame_key(item, float(t)))
    assert _ready_count(data, [item], times, 1, 10) == len(times) - 1
    # read again once the case is reloaded
    data.reload()
    assert not data.failed
    monkeypatch.undo()
    assert data.load_key(key).segments is not None
    assert not data.frame_failed(key)


def test_failed_frames_are_not_read_ahead(session, monkeypatch):
    from lagoonviz.core.data.manager import BackgroundLoader

    data = session.data
    item = next(i.id for i in session.scene if i.kind == "mooring")
    times = data.dataset_times(data.dataset(item))
    for t in times[1:]:
        data.failed[data.frame_key(item, float(t))] = "broken"
    loader = BackgroundLoader(data, workers=1)
    asked = []
    monkeypatch.setattr(loader, "request", lambda key, *a, **k: asked.append(key))
    loader.prefetch([item], float(times[0]), frames_ahead=8, times=times)
    loader.shutdown()
    assert asked == []


def test_the_view_does_not_wait_for_a_frame_that_failed():
    """The 3D view is busy while a frame it wants is not shown, but not for one that
    could not be read or drawn: playing waited for that one for ever."""
    from types import SimpleNamespace

    from lagoonviz.core.data.manager import FrameKey
    from lagoonviz.gui.panels.viewport import Viewport3D as Viewport

    key = FrameKey("case", "coral_mooring", 3, ("Tension",))
    problems = {}
    said = []
    view = SimpleNamespace(
        _wanted={"mooring-1": key, "body-1": FrameKey("case", "body", 3, ())},
        _shown_keys={"body-1": FrameKey("case", "body", 3, ())},
        _failed_keys={},
        session=SimpleNamespace(scene={"mooring-1": None}),
        statusMessage=SimpleNamespace(emit=said.append),
        _problem=lambda item, text: problems.__setitem__(item, text),
    )
    busy = Viewport.busy.fget
    assert busy(view)
    Viewport._on_loaded(view, key, None, ValueError("cannot reshape array"))
    assert not busy(view)
    assert "not read" in problems["mooring-1"] and "Could not read frame 3" in said[0]
    # the next frame is waited for again
    view._wanted["mooring-1"] = FrameKey("case", "coral_mooring", 4, ("Tension",))
    assert busy(view)


def test_cmd_arrow_in_the_view_steps_the_time():
    """The 3D view has the keys while it has the focus (after a click or a zoom in
    it): Cmd (Ctrl) + left or right went to it and moved the view a tenth of it -
    nothing to see zoomed in - instead of one output back or forth."""
    from types import SimpleNamespace

    from lagoonviz.gui.panels.viewport import Viewport3D

    steps, pans = [], []
    view = SimpleNamespace(
        _drawing=None,
        _tracing=None,
        _corridor_edit=None,
        _blocks_edit=None,
        probing=False,
        frameStep=SimpleNamespace(emit=steps.append),
        view=SimpleNamespace(pan=lambda dx, dy: pans.append((dx, dy))),
        _store_camera=lambda: None,
        redraw=lambda: None,
    )
    Viewport3D._on_key(view, {"key": "ArrowRight", "modifiers": ("Control",)})
    Viewport3D._on_key(view, {"key": "ArrowLeft", "modifiers": ("Meta",)})
    Viewport3D._on_key(view, {"key": "ArrowUp", "modifiers": ("Control",)})
    assert steps == [1, -1] and not pans
    Viewport3D._on_key(view, {"key": "ArrowLeft", "modifiers": ()})
    assert pans == [(0.1, 0)]
