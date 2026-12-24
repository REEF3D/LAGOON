# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The shots of a film (lagoonviz.core.shots): their pictures, and that films follow them."""

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core.shots import plan, seconds, shot

A = {"position": [0.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "fov": 40.0}
B = {"position": [10.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "fov": 30.0}


def test_the_pictures_of_the_shots():
    shots = [
        shot({"start": 10, "end": 18, "speed": 8, "view": A, "to": B}),
        shot({"start": 0, "end": 2, "view": B, "fade": 0.5}),
    ]
    assert [seconds(s) for s in shots] == [1.0, 2.0]
    pictures = plan(shots, 25)
    assert len(pictures) == 25 + 50 and [p.shot for p in pictures[24:26]] == [0, 1]
    first, second = pictures[:25], pictures[25:]
    assert first[0].time == 10 and first[1].time == pytest.approx(10 + 8 / 25)
    x = [p.camera["position"][0] for p in first]
    assert x[0] == 0 and 9.9 < x[-1] <= 10 and (np.diff(x) > 0).all()
    assert x[1] < 0.1 and x[12] == pytest.approx(4.7, abs=0.3)  # it starts gently
    assert all(p.light == 1 for p in first)  # a cut
    assert second[0].light < 0.1 and second[25].light == 1 and second[-1].light < 0.1
    assert all(p.camera["position"] == [10.0, 0.0, 10.0] for p in second)  # stands still


def test_a_shot_is_checked():
    for wrong, why in (
        ({"start": 3, "end": 3, "view": A}, "ends after"),
        ({"start": 0, "end": 3}, "camera"),
        ({"start": 0, "end": 3, "view": A, "speed": -1}, "above 0"),
        ({"start": 0, "end": 3, "view": A, "zoom": 1}, "no zoom"),
    ):
        with pytest.raises(ValueError, match=why):
            shot(wrong)


def test_the_session_keeps_them(tmp_path):
    session, events = Session(), []
    session.scene.subscribe(lambda event, _id: events.append(event))
    with pytest.raises(ValueError, match="camera"):
        session.add_shot(0, 1)  # no view yet
    assert session.add_shot(0, 5, 2, "First", A, B, 0.4) == 0
    session.set_camera(B)
    assert session.add_shot(5, 9) == 1 and session.scene.shots[1]["view"] == B
    assert events.count("shots") == 2
    session.change_shot(1, name="Last", speed=4)
    assert session.move_shot(1, -1) == 0
    assert [s["name"] for s in session.scene.shots] == ["Last", "First"]
    session.save(tmp_path / "s.lagoon-session")
    for back in (
        Session.open(tmp_path / "s.lagoon-session"),
        Session.from_script(session.to_script()),
    ):
        assert back.scene.shots == session.scene.shots
    session.previewed_shot = 1  # looked at in the window: the camera is the shot's
    assert session.camera_at(2.5)["position"][0] == pytest.approx(5.0)
    session.previewed_shot = None
    assert session.camera_at(2.5) is None
    session.remove_shot(0)
    assert [s["name"] for s in session.scene.shots] == ["First"]


def test_a_film_of_shots(reef3d_run, tmp_path, monkeypatch):
    from lagoonviz.render import movie, offscreen

    seen, written = [], []

    class View:
        camera = None

        def __init__(self, _session, size, *_a, **_k):
            self.size = size

        def render(self, time=None):
            seen.append((round(time, 3), self.camera["position"][0]))
            return np.full((self.size[1], self.size[0], 4), 200, np.uint8)

    monkeypatch.setattr(movie, "OffscreenView", View)
    monkeypatch.setattr(offscreen, "write_png", lambda _p, image: written.append(image))
    session = Session()
    session.open_case(reef3d_run)
    session.add_shot(1, 2, view=B, fade=0.5)
    session.add_shot(0, 1, 2, view=A)
    movie.write_movie(session, tmp_path / "film", size=(32, 18), fps=4, shots=True)
    assert seen == [(1.0, 10), (1.25, 10), (1.5, 10), (1.75, 10), (0.0, 0), (0.5, 0)]
    assert written[0][0, 0, 0] < 40 and written[1][0, 0, 0] > 100 and written[4][0, 0, 0] == 200
