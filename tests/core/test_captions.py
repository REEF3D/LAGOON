# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Captions of films and saved images (lagoonviz.core.captions): what they keep, the
numbers read from the run's time series, CORAL's output among them, and the letters."""

import math

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core.captions import captions, columns_of, make_room, numbers_at, value_of, written
from lagoonviz.core.data.series import find_series
from lagoonviz.core.legend import layout


@pytest.fixture
def berth(reef3d_run):
    """The test run with an output of CORAL: a ship's surge and two lines."""
    folder = reef3d_run / "REEF3D_CORAL"
    folder.mkdir()
    rows = ["# REEF3D::CORAL 0.1.0", "# t: the time of the fluid", "# t kcs_x a_tension b_tension"]
    rows += [f"{t:g} {5 - 0.4 * t:g} {1000 * t:g} {3000 - 1000 * t:g}" for t in (0, 1, 2, 3)]
    (folder / "berth.dat").write_text("\n".join(rows) + "\n")
    session = Session()
    session.open_case(reef3d_run)
    return session


NUMBERS = [
    {"label": "Passing ship", "value": 8, "unit": "knots", "decimals": 0},
    {
        "label": "Ship at the quay",
        "source": "coral_berth",
        "columns": "kcs_x",
        "unit": "m",
        "from_start": True,
        "signs": ["forward", "aft"],
    },
    {
        "label": "Highest load",
        "source": "coral_berth",
        "columns": "*_tension",
        "factor": 1e-3,
        "unit": "kN",
    },
]


def test_corals_output_is_a_time_series(berth):
    case = berth.data.case("case-1")
    series = case.series["coral_berth"].read()
    assert series.names == ["kcs_x", "a_tension", "b_tension"]
    assert series.time.tolist() == [0, 1, 2, 3] and series.value_at("kcs_x", 2.5) == 4.0
    assert "coral_berth" in find_series(case.path)
    # there to choose, not plotted by itself
    assert not any(i.properties.get("source") == "coral_berth" for i in berth.scene)


def test_the_numbers_go_with_the_time(berth):
    berth.set_captions(title="Berth", numbers=NUMBERS)
    assert numbers_at(berth, 0.5) == [
        ("Passing ship", "8", "knots"),
        ("Ship at the quay", "0.2", "m aft"),
        ("Highest load", "2.5", "kN"),
    ]
    assert numbers_at(berth, 3.0)[2] == ("Highest load", "3.0", "kN")  # the other line now
    assert numbers_at(berth, 0.0)[1] == ("Ship at the quay", "0.0", "m")
    assert numbers_at(berth, 9.0)[1][1] == "\u2013"  # after the record


def test_how_numbers_are_written():
    n = captions({"numbers": [{"value": 1, "unit": "m", "decimals": 1}]})["numbers"][0]
    assert written(n, -0.04) == ("0.0", "m") and written(n, -1.25)[0][0] == "\u2212"
    assert written(n, math.nan) == ("\u2013", "m")
    assert columns_of("a_*, x", ["x", "a_1", "a_2", "b"]) == ["x", "a_1", "a_2"]
    assert columns_of("", ["x", "y"]) == ["x"]
    n = captions({"numbers": [{"source": "gone"}]})["numbers"][0]
    assert math.isnan(value_of(n, None, 1.0))


def test_the_session_keeps_them(berth, tmp_path):
    events = []
    berth.scene.subscribe(lambda event, _id: events.append(event))
    given = berth.set_captions(title="Berth", note="8 times real time", numbers=NUMBERS, size=9)
    assert events == ["captions"] and given["size"] == 3.0
    assert berth.set_captions(size=1)["title"] == "Berth"  # what is not given stays
    berth.save(tmp_path / "s.lagoon-session")
    for back in (
        Session.open(tmp_path / "s.lagoon-session"),
        Session.from_script(berth.to_script()),
    ):
        assert back.scene.captions == berth.scene.captions
    berth.set_captions(reset=True)
    assert berth.scene.captions == {} and "set_captions" not in berth.to_script()
    with pytest.raises(ValueError, match="no colour"):
        berth.set_captions(colour="red")
    with pytest.raises(ValueError, match="no name"):
        berth.set_captions(numbers=[{"name": "x"}])


def test_the_time_and_the_bars_make_room():
    own = layout()
    assert make_room(own, {}) == own
    moved = make_room(own, captions({"title": "a", "numbers": NUMBERS}))
    assert moved["time"] == "upper right" and moved["bars"] == "upper right"
    assert make_room(own, captions({"note": "a"})) == own


def test_the_letters_on_a_picture(berth):
    from lagoonviz.render.captions import caption_overlay

    assert caption_overlay(berth) is None
    berth.set_captions(title="Berth", subtitle="a test", note="slow", numbers=NUMBERS)
    overlay = caption_overlay(berth)
    grey = np.full((540, 960, 4), 120, np.uint8)
    grey[..., 3] = 255
    drawn = {t: overlay(grey, t)[..., 0] != 120 for t in (0.5, 3.0)}
    one = drawn[0.5]
    assert one[:70, 30:300].any() and one[440:, 30:].any() and one[480:, 860:].any()
    assert not one[90:420].any() and (grey[..., 0] == 120).all()
    # what changes with the time is the numbers' line; the labels stay where they are
    changed = drawn[0.5] != drawn[3.0]
    assert changed[480:].any() and not changed[:475].any()


def test_films_and_images_have_them(berth, tmp_path, monkeypatch):
    from lagoonviz.render import movie, offscreen

    class View:
        def __init__(self, _session, size, *_a, **_k):
            self.size = size

        def render(self, _time=None):
            return np.full((self.size[1], self.size[0], 4), 120, np.uint8)

    monkeypatch.setattr(movie, "OffscreenView", View)
    plain = offscreen.render_session(berth, (320, 180))
    berth.set_captions(title="Berth")
    assert (offscreen.render_session(berth, (320, 180)) != plain).any()
    written = []
    monkeypatch.setattr(offscreen, "write_png", lambda _p, image: written.append(image))
    movie.write_movie(berth, tmp_path / "film", times=[0.0, 1.0], size=(320, 180))
    assert len(written) == 2 and all((image != 120).any() for image in written)


def test_a_logo_in_a_corner(tmp_path):
    """LAGOON's own logos by name, or a picture file; on a light plate, clear of the words."""
    from PIL import Image

    from lagoonviz.render.captions import caption_overlay, logo_room

    session = Session()
    session.set_captions(logo="REEF3D")  # a logo alone is enough
    grey = np.full((540, 960, 4), 120, np.uint8)
    grey[..., 3] = 255
    drawn = (caption_overlay(session)(grey, 0.0)[..., :3] != 120).any(axis=2)
    rows, columns = np.nonzero(drawn)
    assert columns.min() > 750 and columns.max() == 960 - 20 - 1 and rows.max() < 80
    corner, reach = logo_room(session.scene.captions, 960, 540)
    assert corner == "upper right" and reach == pytest.approx(rows.max() + 1, abs=1)
    # a file, without a plate, over the note in the same corner
    Image.new("RGBA", (40, 20), (255, 0, 0, 255)).save(tmp_path / "ours.png")
    said = session.set_captions(
        logo=str(tmp_path / "ours.png"), logo_corner="lower right", logo_plate=False, note="slow"
    )
    assert said["logo"].endswith("ours.png")
    red = caption_overlay(session)(grey, 0.0)
    red = (red[..., 0] > 200) & (red[..., 1] < 30)
    assert red[440:485, 780:].any() and not red[485:].any() and not red[:300].any()
    for wrong, why in (
        ({"logo": str(tmp_path / "none.png")}, "no picture"),
        ({"logo_corner": "middle"}, "logo_corner"),
    ):
        with pytest.raises(ValueError, match=why):
            session.set_captions(**wrong)
    session.save(tmp_path / "s.lagoon-session")
    for back in (
        Session.open(tmp_path / "s.lagoon-session"),
        Session.from_script(session.to_script()),
    ):
        assert back.scene.captions == session.scene.captions
    # a file that is gone: a picture without it, not none
    (tmp_path / "ours.png").unlink()
    assert (caption_overlay(session)(grey, 0.0)[400:, 600:, :3] == 255).any()
    assert logo_room(session.scene.captions, 960, 540) is None
    session.set_captions(note="fast")  # (and the rest can still be changed)


def test_the_bars_keep_clear_of_the_logo():
    from lagoonviz.core.legend import place

    own = layout()
    upper = captions({"logo": "REEF3D"})
    assert make_room(own, upper) == own  # nothing in its corner
    assert make_room(own | {"time": "upper right"}, upper)["time"] == "lower right"
    left = make_room(own, captions({"logo": "LAGOON", "logo_corner": "upper left"}))
    assert left["time"] == "upper right" and left["bars"] == "lower left"
    # every corner taken: the bars under the logo
    all_ = captions({"logo": "REEF3D", "title": "a", "numbers": NUMBERS})
    assert make_room(own, all_)["bars"] == "upper right"
    free = place(1920, 1080, 1, own | {"bars": "upper right", "time": "upper right"})
    under = place(
        1920,
        1080,
        1,
        own | {"bars": "upper right", "time": "upper right"},
        logo=("upper right", 130.0),
    )
    assert under.time.y == free.time.y + 130 and under.bars[0].y == free.bars[0].y + 130
