# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The hall of the Wave basin look and what there is in it (lagoonviz.core.basin, .looks)."""

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core.basin import (
    CEILING,
    as_before,
    floors,
    furniture,
    gauges,
    hall,
    shell,
    wave_maker,
)
from lagoonviz.core.data.sea_waves import makes_waves
from lagoonviz.core.looks import (
    INDOOR_OPTIONS,
    OWN_OPTIONS,
    SEA_GROUPS,
    SEA_OPTIONS,
    WATER_LOOKS,
    options_of,
    sea_options,
)


def _points(solids) -> np.ndarray:
    return np.concatenate([s.points.reshape(-1, 3) for s in solids.values()])


def test_the_hall_is_as_large_as_the_domain_asks_for():
    basin = hall((-7, -6, 0), (10, 6, 1), 0.6, 0.0)
    assert basin.unit == 1.0 and basin.deck == pytest.approx(0.85) and basin.ceiling == CEILING
    assert basin.middle == (1.5, 0.0) and basin.deep == pytest.approx(0.6)
    sea = hall((0, 0, -20), (900, 600, 5), 0.0, -20.0)
    flume = hall((0, 0, 0), (1.0, 0.2, 0.3), 0.2, 0.0)
    assert sea.unit == 20.0 and flume.unit == pytest.approx(0.2)
    # the floor round it stays dry, and what is high fits under the ceiling
    assert hall((0, 0, -20), (900, 600, 5), 0.0, -20.0, waves=10.0).deck == 8.5
    tower = hall((0, 0, 0), (40, 40, 30), 10.0, 0.0)
    assert tower.level + tower.ceiling * tower.unit > 30
    without = hall((0, 0, 9.8), (20, 10, 10.2), 10.0)  # no bed: as deep as such a basin is
    assert without.floor == pytest.approx(9.4)
    assert hall((0, 0, 0), (10, 0, 1), 0.5, 0.0).size[1] > 0
    # it stands still while the water level found and what floats move a little
    heaved = hall((-7, -6, 0), (10, 6, 1.4), 0.62, 0.0)
    assert as_before(basin, heaved) is basin and as_before(sea, basin) is basin
    higher = hall((-7, -6, 0), (10, 6, 1), 0.9, 0.0)
    assert as_before(basin, higher) is higher and as_before(None, higher) is higher


def test_its_parts_stand_round_the_domain():
    basin = hall((-7, -6, 0), (10, 6, 1), 0.6, 0.0)
    around = _points(floors(basin, maker=True))
    x0, x1, y0, y1 = basin.walls
    assert np.ptp(around[:, 0]) == pytest.approx(x1 - x0, rel=1e-5)
    flat = around[np.isclose(around[:, 2], basin.deck)]
    inside = (flat[:, 0] > -6.99) & (flat[:, 0] < 9.99) & (np.abs(flat[:, 1]) < 5.99)
    assert not inside.any()  # nothing over the water
    middle = np.array([*basin.middle, basin.level + 1.0])
    for name, corners in shell(basin).items():  # they face into the hall
        for a, b, c in corners.astype(float):
            assert np.dot(np.cross(b - a, c - a), middle - a) > 0, name
    boards = _points(wave_maker(basin))
    assert boards[:, 0].max() < -7 and boards[:, 2].max() < basin.deck
    things = _points(furniture(basin))
    out = (things[:, 0] < -7) | (things[:, 0] > 10) | (np.abs(things[:, 1]) > 6)
    assert out.all() and things[:, 2].min() >= basin.deck - 1e-6


def test_the_wall_goes_up_with_a_bed_that_is_higher_than_the_floor():
    basin = hall((0, 0, 0), (20, 10, 4), 2.0, 0.0)

    def rim(places):
        return np.where(places[:, 0] > 15, 3.0, 0.0)

    low, high = floors(basin), floors(basin, rim)
    assert _points(low)[:, 2].max() < 2.3
    kerb = high["tiles"].points.reshape(-1, 3)
    kerb = kerb[kerb[:, 2] > basin.deck + 1e-6]
    assert kerb[:, 2].max() == pytest.approx(3.03) and kerb[:, 0].min() > 14


def test_gauges_stand_on_the_bed():
    basin = hall((0, 0, 0), (20, 10, 1), 0.6, 0.0)
    solids = gauges(basin, np.array([[5.0, 5.0], [9.0, 2.0]]), [0.0, -np.inf], np.eye(3)[:2])
    points = _points(solids)
    assert points[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert points[:, 2].max() > basin.deck
    assert {tuple(c) for c in solids["paint"].colors} >= {(1, 0, 0), (0, 1, 0)}


def test_what_there_is_not_in_a_hall_is_off():
    basin = sea_options(None, "wave_basin")
    assert set(basin) == set(SEA_OPTIONS)
    assert all(basin[k] for k in SEA_GROUPS["Wave basin"] if k != "soft_light")
    assert basin["soft_light"] == 0.0  # (lamps and windows as they are)
    assert (
        sea_options({"looks": {"wave_basin": {"soft_light": 3.0}}}, "wave_basin")["soft_light"] == 1
    )
    out = set(SEA_OPTIONS) - set(INDOOR_OPTIONS)
    assert {"ocean", "land", "rain", "buildings", "cloud_shadows"} <= out
    assert not any(basin[k] for k in out - {"season"})
    # whatever the session wants of them in the other looks
    all_on = sea_options({"land": True, "rain": 1.0, "season": "winter"}, "wave_basin")
    assert not all_on["land"] and not all_on["trees"] and not all_on["rain"]
    assert all_on["season"] == "summer"
    # nor has another look a hall
    for look in ("sea", "harbour"):
        assert not any(
            sea_options({"hall": True, "soft_light": 1.0}, look)[k]
            for k in SEA_GROUPS["Wave basin"]
        )
        assert "hall" not in options_of(look)


def test_it_keeps_its_own_waves_and_paint():
    session = Session()
    session.set_sea_look(ripples=1.5, foam=0.5)
    basin = session.set_sea_look(look="wave_basin")
    assert basin["ripples"] == 0.0 and basin["foam"] == 0.5
    assert basin["weathering"] is False and OWN_OPTIONS["wave_basin"]["ripples"] == 0.0
    session.set_sea_look(ripples=0.2, hall=False, look="wave_basin")
    session.set_sea_look(ripples=2.0, look="sea")
    assert session.set_sea_look(look="wave_basin")["ripples"] == 0.2
    assert session.set_sea_look(look="sea")["ripples"] == 2.0
    again = Session.from_script(session.to_script())
    assert again.scene.sea_look == session.scene.sea_look
    with pytest.raises(ValueError, match="unknown look"):
        session.scene.set_sea_look({"looks": {"pond": {"hall": True}}})
    assert list(WATER_LOOKS) == ["sea", "harbour", "wave_basin"]


def test_which_runs_make_waves(tmp_path):
    assert not makes_waves(tmp_path)
    (tmp_path / "ctrl.txt").write_text("B 90 1\nB 98 2\n")
    assert makes_waves(tmp_path)
    (tmp_path / "ctrl.txt").write_text("B 60 1\nW 10 0.5\n")
    assert not makes_waves(tmp_path)
