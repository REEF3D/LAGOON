# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Long-term fatigue from a scatter diagram: the table read and written, binned
from a hindcast, the runs' models, the sections' damage, the sum by probability."""

import math

import numpy as np
import pytest

from lagoonviz.core.coral import KINDS
from lagoonviz.core.coral import longterm as lt
from lagoonviz.core.coral.fatigue import YEAR, damage, tube_properties
from lagoonviz.core.coral.run import find_coral


def test_the_table_is_read_and_written():
    sc = lt.read_csv("Hs, Tp, dir, U, p\n1.5, 7, 30, 8, 0.6\n3.0, 9, 0, 14, 0.4\n")
    assert [(s.Hs, s.Tp, s.direction, s.U, s.probability) for s in sc.states] == [
        (1.5, 7.0, 30.0, 8.0, 0.6),
        (3.0, 9.0, 0.0, 14.0, 0.4),
    ]
    hours = lt.read_csv("# a site\nhs;tp;hours\n1.25;6.5;4000\n2.75;8.5;1000\n")
    assert [s.probability for s in hours.states] == pytest.approx([0.8, 0.2])
    sc.settings.duration, sc.source = 1800.0, "mine"
    back = lt.read_csv(lt.write_csv(sc))
    assert back.states == sc.states and back.settings.duration == 1800 and back.source == "mine"
    with pytest.raises(ValueError, match="Hs and Tp"):
        lt.read_csv("a,b\n1,2\n")
    with pytest.raises(ValueError, match="probability"):
        lt.read_csv("Hs,Tp\n1,2\n")


def test_binned_from_a_hindcast():
    rng = np.random.default_rng(3)
    n = 5000
    hs = rng.uniform(0.1, 3.9, n)
    tp = 5 + 2 * hs
    frm = np.where(rng.random(n) < 0.7, 270.0, 0.0)  # from the west and from the north
    wind = 4 * hs
    sc = lt.from_series(hs, tp, frm, wind, None, 1.0, 2.0, 4, 0.0, "test")
    assert sc.total == pytest.approx(1.0)
    by_dir = {}
    for s in sc.states:
        by_dir[s.direction] = by_dir.get(s.direction, 0) + s.probability
    # from the west: travelling east (x, 0 deg); from the north: travelling south (270 deg)
    assert by_dir[0.0] == pytest.approx(0.7, abs=0.02)
    assert by_dir[270.0] == pytest.approx(0.3, abs=0.02)
    low = next(s for s in sc.states if s.Hs == 0.5 and s.Tp == 5.0 and s.direction == 0.0)
    hours = (hs < 1) & (tp < 6) & (frm == 270.0)
    assert low.U == pytest.approx(np.mean(wind[hours]), rel=1e-3)  # the mean of the bin's hours

    # the model's frame turned 90 deg against north: travelling east is the model's -y
    def turned(east, north):
        return north, -east

    sc = lt.from_series(hs, tp, frm, wind, turned, 1.0, 2.0, 4)
    assert {round(s.direction) for s in sc.states} == {270, 180}
    one = lt.from_series(hs, tp, frm, wind, None, 1.0, 2.0, 1, least=0.12)
    assert all(s.direction == 0 for s in one.states) and "left out" in one.source


def test_each_run_is_the_model_in_its_sea_state():
    model = KINDS["monopile"].example()
    settings = lt.Settings(duration=600, transient=100)
    text = lt.case_text(model, lt.SeaState(2.5, 9.0, 30.0, 12.0, 0.1), settings, 2)
    assert "waves jonswap Hs 2.5 Tp 9 gamma 3.3 seed 2 direction 30" in text
    assert "time dt 0.005 end 700" in text and "fluid_coupling" not in text
    assert "beam_sensor owt_mud" in text and "beam_sensor owt_twr" in text
    assert model.waves.kind == "reef3d"  # the model itself unchanged
    settings.components = 64
    text = lt.case_text(model, lt.SeaState(2.5, 9.0, 30.0, 12.0, 0.1), settings, 2)
    assert "seed 2 direction 30 n 64" in text
    rotor = lt.run_model(model, lt.SeaState(2, 8, 0, 30, 0.1), settings, 1)
    assert rotor.rotor.wind == 0 or not model.rotor.modelled
    jacket = lt.run_model(KINDS["jacket"].example(), lt.SeaState(2, 8, 0, 10, 1), settings, 1)
    assert "member_sensor" in jacket.text()


def test_each_run_starts_settled():
    """CORAL's static equilibrium first, with an operating rotor's mean thrust."""
    assert lt.Settings().settle and lt.Settings().transient == lt.TRANSIENT_SETTLED == 30.0
    model = KINDS["monopile"].example()
    state = lt.SeaState(2.5, 9.0, 0.0, 12.0, 0.1)
    lines = lt.case_text(model, state, lt.Settings(), 1).splitlines()
    assert lines[-1] == "static"  # a lumped RNA: gravity and the mean of the waves' loads
    # a modelled rotor, operating in the wind of the sea state: its mean thrust
    model.rotor.blade, model.rotor.airfoils, model.rotor.structure = "b.dat", ["a.dat"], "s.dat"
    assert lt.start_line(lt.run_model(model, state, lt.Settings(), 1)) == "static thrust"
    above = lt.run_model(model, lt.SeaState(2.5, 9.0, 0.0, 30.0, 0.1), lt.Settings(), 1)
    assert lt.start_line(above) == "static"  # above cut-out: idling
    text = lt.case_text(model, state, lt.Settings(settle=False), 1)
    assert not any(line.startswith("static") for line in text.splitlines())


def test_a_section_under_a_known_moment():
    D, t = 6.0, 0.06
    time = np.arange(0, 100, 0.05)
    M = 2.0e7 * np.sin(2 * math.pi * 0.1 * time)
    cols = {"x_Fz": np.full_like(time, -3.0e6), "x_Mx": 0 * M, "x_My": M}
    spots = lt.section_fatigue(cols, "x", D, t, "D-air", 1.2, "tower base", 100.0)
    assert len(spots) == 16
    _A, W = tube_properties(D, t)
    worst = max(spots, key=lambda h: h.damage)
    rng = 2 * 2.0e7 / W * 1.2
    assert worst.point in (1, 9) and worst.largest == pytest.approx(rng, rel=1e-3)
    assert worst.damage == pytest.approx(10 * damage([rng], [1.0], "D-air", t), rel=0.06)
    assert lt.section_fatigue(cols, "y", D, t, "D-air", 1.0, "", 100.0) == []


def _fake_runs(model, scatter, folder, moments):
    """Runs of a monopile with a moment swinging at the mudline (one per sea state)."""
    time = np.arange(0, scatter.settings.transient + scatter.settings.duration, 0.05)
    for i, amplitude in enumerate(moments):
        case = folder / lt.case_name(i, 1)
        case.mkdir(parents=True, exist_ok=True)
        M = amplitude * np.sin(2 * math.pi * 0.1 * time)
        z = np.zeros_like(time)
        cols = {"t": time, "owt_mud_Fz": z, "owt_mud_Mx": z, "owt_mud_My": M,
                "owt_twr_Fz": z, "owt_twr_Mx": z, "owt_twr_My": 0.1 * M}  # fmt: skip
        header = "# " + " ".join(cols) + "\n"
        np.savetxt(case / lt.output_name(model), np.column_stack(list(cols.values())),
                   header=header[2:-1], comments="# ")  # fmt: skip
        (case / "done").touch()


def test_the_damage_summed_by_probability(tmp_path):
    model = KINDS["monopile"].example()
    states = [lt.SeaState(1, 6, 0, 8, 0.75), lt.SeaState(3, 9, 0, 14, 0.25)]
    sc = lt.Scatter(states, lt.Settings(duration=200, transient=20, dff=3.0))
    _fake_runs(model, sc, tmp_path, [1.0e7, 4.0e7])
    result = lt.evaluate(model, sc, tmp_path)
    assert result.counted == 2 and result.coverage == pytest.approx(1.0)
    mud = result.by_place()["monopile at the mudline"]
    D, t = model.pile[0].D, model.pile[0].t
    _A, W = tube_properties(D, t)
    per_s = [damage([2 * M / W], [0.1], "D-seawater-CP", t) for M in (1.0e7, 4.0e7)]
    expected = [p * d * YEAR for p, d in zip((0.75, 0.25), per_s, strict=True)]
    assert mud.by_state == pytest.approx(expected, rel=0.03)
    assert mud.per_year == pytest.approx(sum(expected), rel=0.03)
    assert mud.life(3.0) == pytest.approx(1 / (3 * sum(expected)), rel=0.03)
    assert "tower base" in result.by_place()
    # a sea state not run: counted without it, and said
    (tmp_path / lt.case_name(1, 1) / "done").unlink()
    part = lt.evaluate(model, sc, tmp_path)
    assert part.counted == 1 and part.coverage == pytest.approx(0.75)
    assert "1 of 2 sea states not run yet" in part.notes[0]


@pytest.mark.skipif(not find_coral(), reason="no CORAL program")
def test_coral_runs_the_sea_states(tmp_path):
    model = KINDS["monopile"].example()
    model.dt = 0.01
    states = [lt.SeaState(1.5, 7, 0, 8, 0.6), lt.SeaState(3.0, 9, 30, 14, 0.4)]
    sc = lt.Scatter(states, lt.Settings(duration=20, transient=10, cores=2))
    cases = lt.write_cases(model, sc, tmp_path)
    assert len(cases) == 2 and (tmp_path / "run_all.sh").is_file()
    seen = []
    assert lt.run_cases(cases, None, 2, lambda f, t: seen.append(f)) == []
    assert all(lt.is_done(c) for c in cases) and seen[-1] == 1.0
    result = lt.evaluate(model, sc, tmp_path)
    assert result.counted == 2 and result.worst(1)[0].per_year > 0
    # written again the same: the runs are kept
    lt.write_cases(model, sc, tmp_path)
    assert all(lt.is_done(c) for c in cases)


def test_a_tower_table_gets_the_wall_of_its_stiffness():
    """An OpenFAST tower (mass and EI per station, no wall): the tube of its diameter
    with that second moment of area, at the tower base's welds."""
    from lagoonviz.core.coral.monopile import Station

    D, t, E = 5.6, 0.032, 2.1e11
    EI = E * math.pi / 64 * (D**4 - (D - 2 * t) ** 4)
    assert lt.wall(Station(20.0, D, 0.0, 4900.0, EI), E) == pytest.approx(t, rel=1e-9)
    assert lt.wall(Station(20.0, D, 0.04), E) == 0.04  # its own
    assert lt.wall(Station(20.0, 0.1, 0.0, 4900.0, EI), E) == 0.0  # no tube fits
    model = KINDS["monopile"].example()
    model.tower = [Station(10.0, D, 0.0, 4900.0, EI), Station(80.0, 4.0, 0.0, 3000.0, EI / 3)]
    found = {label: (d, tt) for label, _p, d, tt, *_ in lt.sections(model, lt.Settings())}
    assert found["tower base"] == (D, pytest.approx(t, rel=1e-9))
