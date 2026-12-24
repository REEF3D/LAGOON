# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Sea look's sky (lagoonviz.render.sky): the air's colours, clouds and light."""

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core.looks import DEFAULT_SKY, SKIES
from lagoonviz.core.session import direction_of
from lagoonviz.render import cinematic, sky


SUN = (-0.88, 0.24, 0.41)


def _at(azimuth, elevation):
    return np.array([direction_of(azimuth, elevation)])


def test_every_sky_has_its_weather():
    assert tuple(sky.SKIES) == SKIES and DEFAULT_SKY in SKIES
    with pytest.raises(ValueError, match="unknown sky"):
        Session().set_sky("green")


def test_blue_overhead_and_pale_at_the_horizon():
    sun = direction_of(0, 30)
    zenith = sky.sky_picture(_at(180, 85), sun, "clear", 0.0)[0]
    horizon = sky.sky_picture(_at(180, 1), sun, "clear", 0.0)[0]
    assert zenith[2] > 1.4 * zenith[0]
    assert horizon.mean() > zenith.mean() and np.ptp(horizon) < 0.12


def test_a_low_sun_is_warm_and_weaker():
    noon, evening = sky.sunlight(np.radians(60)), sky.sunlight(np.radians(2))
    assert noon[2] / noon[0] > 0.7 and evening[2] / evening[0] < 0.2
    assert evening.sum() < 0.5 * noon.sum()
    glow = sky.sky_picture(_at(0, 3), direction_of(0, 2), "clear", 0.0)[0]
    assert glow[0] > glow[2] + 0.1  # yellow to red on its side


def test_clouds_cover_what_the_sky_says():
    from lagoonviz.render.sky import _cloud_layers

    sun = tuple(round(v, 3) for v in direction_of(40, 24))
    share = {name: float((_cloud_layers(name, sun)[0][0] > 0.05).mean()) for name in SKIES}
    assert share["clear"] == 0 and share["overcast"] == 1
    assert share["hazy"] < share["fair"] < 0.35 and 0.45 < share["cloudy"] < 0.65


def test_the_look_keeps_its_light_in_its_own_sky():
    colour, sun, _, around = cinematic.scene_light(cinematic.SEA)
    assert sun == pytest.approx(cinematic.SEA.sun, rel=0.01)
    assert around == pytest.approx(cinematic.SEA.ambient, rel=0.01)
    _, dull, _, bright = cinematic.scene_light(cinematic.with_sun(cinematic.SEA, sky="overcast"))
    assert dull < 0.1 * sun and bright > around  # hardly any shadows, more light around
    # the looks without a made sky do not know the weather
    ocean = cinematic.PRESETS["open_ocean"]
    assert cinematic.scene_light(cinematic.with_sun(ocean, sky="overcast"))[1] == ocean.sun


def test_the_picture_has_no_seam_at_the_horizon():
    preset = cinematic.SEA
    above = cinematic.clouded_colours(_at(100, 0.3), preset)[0]
    below = cinematic.clouded_colours(_at(100, -0.05), preset)[0]
    assert np.abs(above - below).max() < 0.15


def test_the_session_keeps_its_sky(tmp_path):
    session, events = Session(), []
    session.scene.subscribe(lambda event, _id: events.append(event))
    session.set_sky("overcast")
    assert events == ["sky"] and not session.stack.can_undo
    session.save(tmp_path / "s.lagoon-session")
    assert Session.open(tmp_path / "s.lagoon-session").scene.sky == "overcast"
    assert "session.set_sky('overcast')" in session.to_script()
    assert Session.from_script(session.to_script()).scene.sky == "overcast"
    session.set_sky()
    assert session.scene.sky is None and "set_sky" not in session.to_script()


def test_after_sunset():
    up = np.array([[0.0, 0.6, 0.8], [0.0, -0.6, 0.8]])
    day, evening, night = (
        float(np.clip(sky.sky_picture(up, SUN, name, 0.0), 0, 1).mean())
        for name in ("fair", "evening", "night")
    )
    assert day > 1.5 * evening > 3 * night > 0
    assert [sky.lamps(name) for name in ("fair", "hazy")] == [0, 0]
    assert 0 < sky.lamps("evening") < sky.lamps("night") == 1
    # in the evening the sun is gone wherever it is set to: a glow low over that side
    low = np.array([[-0.99, 0.0, 0.05], [0.99, 0.0, 0.05]])
    glow = sky.sky_picture(low, (-0.9, 0.0, 0.6), "evening")
    assert glow[0, 0] > 1.15 * glow[1, 0] and glow[0, 0] > glow[0, 2]
    bright = [cinematic.scene_light(cinematic.with_sun(cinematic.SEA, sky=n))[3] for n in sky.SKIES]
    assert min(bright) == bright[-1]


def test_clouds_move():
    d = cinematic.cube_directions(32)[2].reshape(-1, 3)
    d = d[d[:, 2] > 0.2]
    here, there = (sky.sky_picture(d, SUN, "cloudy", drift=at) for at in ((0, 0), (0.4, 0.1)))
    assert np.abs(here - there).max() > 0.05
    clear = [sky.sky_picture(d, SUN, "clear", drift=at) for at in ((0, 0), (0.4, 0.1))]
    np.testing.assert_array_equal(*clear)
