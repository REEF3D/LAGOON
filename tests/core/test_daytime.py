# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The time of day (lagoonviz.core.daytime): where the sun is, and the session's clock."""

import numpy as np
import pytest

from lagoonviz.core import Session, daytime
from lagoonviz.core.daytime import Clock


def test_the_sun_over_the_year():
    # Trondheim, 63.4 N: at noon it stands 90 - latitude + declination high, in the south
    for (month, day), high in (((6, 21), 50.0), ((3, 20), 26.4), ((12, 21), 3.2)):
        bearing, height = daytime.sun_at(12.0, month, day, 63.4)
        assert bearing == pytest.approx(180, abs=0.1) and height == pytest.approx(high, abs=0.6)
    # it rises in the east and sets in the west on the day of the equinox
    assert daytime.sun_at(6.0, 3, 20, 50.0)[0] == pytest.approx(90, abs=1)
    assert daytime.sun_at(18.0, 3, 20, 50.0)[0] == pytest.approx(270, abs=1)
    up, down = daytime.rises(3, 20, 50.0)
    assert up == pytest.approx(6, abs=0.2) and down == pytest.approx(18, abs=0.2)
    # midnight sun and polar night
    assert daytime.rises(6, 21, 70.0) is None and daytime.sun_at(0.0, 6, 21, 70.0)[1] > 0
    assert daytime.rises(12, 21, 70.0) is None and daytime.sun_at(12.0, 12, 21, 70.0)[1] < 0
    # south of the tropics it is in the north at noon
    assert daytime.sun_at(12.0, 6, 21, -35.0)[0] == pytest.approx(0, abs=0.1)


def test_a_clock_goes_with_the_run():
    still, lapse, real = Clock(18.0), Clock(18.0, until=30.0), Clock(18.0, real=True)
    assert still.hour_at(50, 0, 100) == 18 and not still.moves
    assert [lapse.hour_at(t, 0, 100) for t in (-5, 0, 50, 100)] == [18, 18, 24, 30]
    assert real.hour_at(7200, 0, 100) == 20 and real.moves
    assert daytime.spoken(25.5) == "01:30" and daytime.spoken(23.9999) == "00:00"
    # north is where the model has it: the noon sun is across from it
    azimuth, _ = Clock(12.0, latitude=50.0).sun(0, 0, 1, 90.0, None)
    assert azimuth == pytest.approx(270, abs=0.1)
    assert Clock(12.0).sun(0, 0, 1, 120.0, 50.0)[0] == pytest.approx(300, abs=0.1)
    for wrong in ({"month": 2, "day": 30}, {"month": 13}, {"latitude": 95.0}, {"hour": np.nan}):
        with pytest.raises(ValueError):
            Clock(**wrong)
    assert daytime.clock_from({"hour": "late"}) is None and daytime.clock_from(None) is None


def test_the_session_keeps_the_time_of_day(tmp_path):
    session, events = Session(), []
    session.scene.subscribe(lambda event, _id: events.append(event))
    session.set_sky("night")
    session.set_time_of_day(12.0, (3, 20), latitude=60.0, until=27.5)
    assert events[-2:] == ["sun", "sky"] and session.scene.sky is None  # the clock says when
    assert not session.stack.can_undo and session.hour_of_day() == 12.0
    azimuth, height = session.sun_angles()
    assert azimuth == pytest.approx(270, abs=0.5) and height == pytest.approx(30, abs=0.6)
    np.testing.assert_allclose(session.sun_direction(), (0, -0.866, 0.5), atol=0.02)
    session.save(tmp_path / "s.lagoon-session")
    for other in (Session.open(tmp_path / "s.lagoon-session"),
                  Session.from_script(session.to_script())):  # fmt: skip
        assert other.scene.clock == session.scene.clock
    session.set_sun(40.0, 20.0)  # by hand again
    assert session.scene.clock is None and session.sun_angles() == (40.0, 20.0)
    session.set_time_of_day(1.0)
    session.set_time_of_day(None)
    assert session.hour_of_day() is None and session.sun_angles() == (40.0, 20.0)
