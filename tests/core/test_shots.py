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


def test_a_shot_with_its_own_words_and_colours(reef3d_run, tmp_path):
    """Captions in place of the film's, whose logo stays; items and colours as they were
    when the shot was made. They are put on for the shot and taken off again."""
    from lagoonviz.core.shots import captions_of

    session = Session()
    session.open_case(reef3d_run)
    water = next(i.id for i in session.scene if i.kind == "free_surface")
    bed = next(i.id for i in session.scene if i.kind == "bathymetry")
    session.set_captions(title="Film", logo="REEF3D", size=1.2)
    session.set_property(water, "variable", "velocity")
    session.set_property(water, "colormap", "turbo")
    session.set_visible(bed, False)
    session.set_sea_look(results=0.8)
    session.add_shot(0, 1, view=A, captions={"title": "Speed"}, shows="now")
    session.set_property(water, "colormap", "ocean")
    session.set_visible(bed, True)
    session.set_sea_look(results=0.0)
    session.add_shot(1, 2, view=A)
    one, plain = session.scene.shots
    said = captions_of(session.scene.captions, one)
    assert (said["title"], said["logo"], said["size"]) == ("Speed", "REEF3D", 1.2)
    assert captions_of(session.scene.captions, plain) == session.scene.captions
    before = session.scene.to_dict()
    shown, item = session.shown_shot, session.scene.get(water)
    assert shown.put(one, words=True) and not shown.put(one, words=True)
    assert item.properties["colormap"] == "turbo" and not session.scene.get(bed).visible
    assert session.scene.sea_look["results"] == 0.8 and session.scene.captions["title"] == "Speed"
    session.save(tmp_path / "s.lagoon-session")  # not what the shot has put on
    assert item.properties["colormap"] == "turbo"
    assert Session.open(tmp_path / "s.lagoon-session").scene.to_dict() == before
    assert shown.put(plain, words=True)
    assert session.scene.to_dict() == before
    # what is changed while it plays stays
    shown.put(one)
    assert session.scene.captions["title"] == "Film"  # (the 3D view shows no captions)
    session.set_property(water, "opacity", 0.5)
    session.set_property(water, "colormap", "viridis")
    shown.take_off()
    assert (item.properties["opacity"], item.properties["colormap"]) == (0.5, "viridis")
    assert session.scene.get(bed).visible
    back = Session.from_script(session.to_script())
    assert back.scene.shots == session.scene.shots
    for wrong in ({"shows": {"items": {water: {"case": "x"}}}}, {"captions": {"name": "x"}}):
        with pytest.raises(ValueError):
            session.change_shot(0, **wrong)
    session.change_shot(0, shows=None, captions=None)
    assert session.scene.shots[0]["shows"] is None


def test_a_film_has_the_words_and_colours_of_its_shots(reef3d_run, tmp_path, monkeypatch):
    from lagoonviz.render import captions, movie, offscreen

    seen = []

    class View:
        camera = None

        def __init__(self, session, size, *_a, **_k):
            self.session, self.size = session, size

        def render(self, time=None):
            seen.append(self.session.scene.get(water).properties["colormap"])
            return np.full((self.size[1], self.size[0], 4), 200, np.uint8)

    class Words:
        def __init__(self, session):
            self.title = session.scene.captions["title"]

        def __call__(self, image, _time):
            seen[-1] += " " + self.title
            return image

    monkeypatch.setattr(movie, "OffscreenView", View)
    monkeypatch.setattr(captions, "CaptionOverlay", Words)
    monkeypatch.setattr(offscreen, "write_png", lambda _p, _image: None)
    session = Session()
    session.open_case(reef3d_run)
    water = next(i.id for i in session.scene if i.kind == "free_surface")
    session.set_captions(title="Film")
    session.set_property(water, "colormap", "turbo")
    session.add_shot(0, 1, view=A, captions={"title": "Own"}, shows="now")
    session.set_property(water, "colormap", "ocean")
    session.add_shot(0, 1, view=A)
    session.add_shot(0, 1, view=A, captions={"title": ""})
    movie.write_movie(session, tmp_path / "film", size=(32, 18), fps=2, shots=True)
    assert seen == ["turbo Own"] * 2 + ["ocean Film"] * 2 + ["ocean"] * 2
    assert session.scene.captions["title"] == "Film"
