# Architect: Hans Bihs
"""The analysis of wave tank runs (lagoonviz.core.nwt): reflection and spurious waves
found where they were put, bound waves told from free ones, second-order theory, the
time window, what cannot be separated said."""

import json
import math

import numpy as np
import pytest
from nwt_fixtures import irregular_tank, regular_tank, write_tank

from lagoonviz.core import nwt
from lagoonviz.core.nwt import Recipe, analyse, difference_coefficient
from lagoonviz.core.tank import tank_section
from lagoonviz.core.waves import G, wavenumber


def test_regular_waves_with_reflection_and_a_spurious_harmonic(tmp_path):
    result = analyse(regular_tank(tmp_path / "tank", kr=0.2, free=0.03))
    assert result.regular and result.solver == "FNPF" and result.depth == 1.0
    assert result.reflection["Kr"] == pytest.approx(0.2, abs=0.005)
    assert result.reflection["H_incident"] == pytest.approx(0.1, rel=0.01)
    assert result.spurious["free_2nd"] == pytest.approx(0.03, abs=0.002)
    # the bound harmonic is that of 2nd-order Stokes waves, and not called spurious
    theory = result.spurious["bound_2nd_theory"]
    assert theory == pytest.approx(0.06, abs=0.003)
    assert result.spurious["bound_2nd"] == pytest.approx(theory, rel=0.05)
    # ten whole periods at the end
    start, end = result.window
    assert (end - start) / 2.0 == pytest.approx(10.0)
    assert [g["used"] for g in result.gauges] == [True] * 7
    assert result.gauges[0]["a1"] > 0 and result.gauges[0]["Tp"] == pytest.approx(2.0, rel=0.05)


def test_clean_waves_have_no_spurious_ones(tmp_path):
    result = analyse(regular_tank(tmp_path / "tank", kr=0.0, free=0.0))
    assert result.reflection["Kr"] < 0.005
    assert result.spurious["free_2nd"] < 0.002
    assert result.spurious["bound_2nd"] == pytest.approx(0.06, abs=0.004)


def test_too_few_gauges_are_said_not_guessed(tmp_path):
    result = analyse(regular_tank(tmp_path / "tank", gauges=(10, 10.6)))
    assert result.reflection["Kr"] == pytest.approx(0.2, abs=0.03)
    assert "free_2nd" not in result.spurious
    note = next(n for n in result.notes if "spurious waves not separated" in n)
    assert "P 51" in note  # gauges that would do
    places = [float(p.split()[2]) for p in note.split("gauges that do: ")[1].split(";")]
    again = analyse(regular_tank(tmp_path / "better", gauges=tuple(places)))
    assert again.spurious["free_2nd"] == pytest.approx(0.03, abs=0.004)


def test_the_gauges_and_the_window_asked_for(tmp_path):
    folder = regular_tank(tmp_path / "tank")
    result = analyse(folder, Recipe(gauges=["P1", "P3", "P5"], start=50, end=71))
    assert result.reflection["gauges"] == ["P1", "P3", "P5"]
    assert result.window == (pytest.approx(51.0), pytest.approx(71.0))  # whole periods
    with pytest.raises(ValueError, match="no gauge P9"):
        analyse(folder, Recipe(gauges=["P9"]))


def test_a_structure_between_the_gauges_is_noticed(tmp_path):
    k = float(wavenumber(0.5, 1.0)[0])

    def eta(x, t):  # partly standing in front of it, a third of the wave behind it
        if x > 14:
            return 0.015 * np.cos(k * x - np.pi * t + 0.7)
        return 0.05 * np.cos(k * x - np.pi * t) + 0.03 * np.cos(-k * x - np.pi * t)

    time = np.arange(0.0, 90.0, 0.05)
    gauges = (10, 10.6, 11.4, 12.5, 16, 19)
    folder = write_tank(tmp_path / "tank", ["B 92 2\nB 93 0.1 2.0"], time, gauges, eta)
    assert any("structure" in n for n in analyse(folder).notes)
    front = analyse(folder, Recipe(gauges=["P1", "P2", "P3", "P4"]))
    assert front.reflection["Kr"] == pytest.approx(0.6, abs=0.01)
    assert not any("structure" in n for n in front.notes)


def test_the_period_from_a_wavelength(tmp_path):
    """B 91 gives the wavelength: the period is found in the gauges."""
    folder = regular_tank(tmp_path / "tank", period=2.0)
    ctrl = folder / "ctrl.txt"
    length = 2 * math.pi / float(wavenumber(0.5, 1.0)[0])
    ctrl.write_text(ctrl.read_text().replace("B 93 0.1 2.0", f"B 91 0.1 {1.03 * length:.4f}"))
    result = analyse(folder)
    assert result.period == pytest.approx(2.0, rel=2e-3)
    assert result.reflection["Kr"] == pytest.approx(0.2, abs=0.01)


def test_a_run_too_short_says_so(tmp_path):
    k = float(wavenumber(0.5, 1.0)[0])
    folder = write_tank(
        tmp_path / "tank",
        ["B 92 2\nB 93 0.1 2.0"],
        np.arange(0.0, 9.0, 0.05),
        (10, 10.6, 11.4),
        lambda x, t: 0.05 * np.cos(k * x - np.pi * t),
    )
    assert any("before the waves have passed the last gauge" in n for n in analyse(folder).notes)


def test_nothing_to_analyse(tmp_path):
    folder = regular_tank(tmp_path / "tank")
    text = (folder / "ctrl.txt").read_text()
    (folder / "ctrl.txt").write_text(text.replace("B 92 4", "").replace("B 93 0.1 2.0", ""))
    with pytest.raises(ValueError, match="no waves"):
        analyse(folder)
    result = analyse(folder, Recipe(waves="regular", period=2.0, height=0.1))
    assert result.reflection["Kr"] == pytest.approx(0.2, abs=0.01)
    (folder / "ctrl.txt").write_text(text)
    (folder / "REEF3D_FNPF_WSF" / "REEF3D-FNPF-WSF-HG.dat").unlink()
    with pytest.raises(ValueError, match="no wave gauges"):
        analyse(folder)


def test_free_surface_lines_when_there_are_no_gauges(tmp_path):
    folder = regular_tank(tmp_path / "tank", gauges=(10,), free=0.03)
    k, k2 = float(wavenumber(0.5, 1.0)[0]), float(wavenumber(1.0, 1.0)[0])
    out = folder / "REEF3D_FNPF_WSFLINE"
    out.mkdir()
    x = np.linspace(0, 60, 601)
    for i in range(300):
        t = 40 + 0.1 * i
        eta = 0.05 * np.cos(k * x - np.pi * t) + 0.01 * np.cos(-k * x - np.pi * t)
        eta += 0.002 * np.cos(k2 * x - 2 * np.pi * t)
        rows = "\n".join(f"{a:.5f} {b:.8f}" for a, b in zip(x, eta, strict=True))
        (out / f"REEF3D-FNPF-wsfline-{i:06d}.dat").write_text(
            f"simtime:  {t}\nnumber of wsf-lines:  1\n\nline_No     y_coord\n1    0.05\n\n"
            f"X 1   P 1\n{rows}\n"
        )
    result = analyse(folder)
    assert result.source == "free surface line (P 52)"
    assert result.reflection["Kr"] == pytest.approx(0.2, abs=0.005)
    assert result.spurious["free_2nd"] == pytest.approx(0.04, abs=0.002)


# ---------------------------------------------------------------- irregular waves
def test_an_irregular_sea_with_bound_and_free_long_waves(tmp_path):
    result = analyse(irregular_tank(tmp_path / "tank", kr=0.1, free_long=0.05))
    assert not result.regular
    assert result.reflection["H_incident"] == pytest.approx(0.06, rel=0.05)
    assert result.reflection["Kr"] == pytest.approx(0.1, abs=0.03)
    long = result.spurious
    assert long["separated"]
    assert long["free_long"] == pytest.approx(0.05, rel=0.25)
    assert long["free_long_reflected"] < 0.3 * long["free_long"]
    # the bound long waves put in are those of second-order theory
    assert long["bound"] == pytest.approx(long["bound_theory"], rel=0.35)
    gauge = result.gauges[0]
    assert gauge["Tp"] == pytest.approx(2.0, rel=0.1) and gauge["waves"] > 300


def test_second_order_difference_waves():
    """Two components of 0.04 m at 2.9 and 3.4 rad/s in 1 m of water: 2.37 mm (REEF3D's
    second-order wave theory, IOWAVE validation 17); and Longuet-Higgins and Stewart's
    radiation stress as the two come together."""
    f = np.array([2.9, 3.4]) / (2 * np.pi)
    assert 1000 * 0.04**2 * difference_coefficient(f[1], f[0], 1.0) == pytest.approx(
        -2.37, abs=0.005
    )
    k = float(wavenumber(0.4, 1.0)[0])
    n = 0.5 * (1 + 2 * k / math.sinh(2 * k))
    group = n * 2 * math.pi * 0.4 / k
    slow = -G * (2 * n - 0.5) / (G - group**2)
    assert difference_coefficient(0.4001, 0.4, 1.0) == pytest.approx(slow, rel=2e-3)


# ---------------------------------------------------------------- the set-up, files
def test_the_test_section(tmp_path):
    from lagoonviz.core.data.setup import read_setup

    folder = regular_tank(tmp_path / "tank")
    assert tank_section(read_setup(folder)) == (6.0, 48.0)
    ctrl = folder / "ctrl.txt"
    ctrl.write_text(ctrl.read_text() + "B 107 50 50 0 1 8\nB 108 0 0 0 1 5\n")
    assert tank_section(read_setup(folder)) == (5.0, 42.0)


def test_the_files_and_the_table(tmp_path):
    folder = regular_tank(tmp_path / "tank")
    recipe = Recipe(times=["end", 3.5], gauges=["P1", "P2", "P3", "P5"])
    result = analyse(folder, recipe)
    result.reflection["nothing"] = float("nan")
    nwt.write_result(result, folder / nwt.POST_FOLDER, recipe)
    data = json.loads((folder / nwt.POST_FOLDER / nwt.RESULT_FILE).read_text())
    assert data["reflection"]["nothing"] is None  # JSON has no NaN
    assert Recipe.from_dict(data["recipe"]) == recipe
    again = nwt.read_result(folder)
    assert again.row() == result.row() and again.window == result.window
    assert nwt.read_result(tmp_path) is None
    path = nwt.write_table([result, again], tmp_path / "nwt.csv")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    assert len(lines) == 3 and lines[0].startswith("case,waves,H target [m]")
    assert Recipe.from_dict({"unknown": 1, "start": None}) == Recipe()
    # Excel: numbers as numbers
    from openpyxl import load_workbook

    sheet = load_workbook(nwt.write_table([result], tmp_path / "new" / "nwt.xlsx")).active
    row = dict(zip(*([c.value for c in line] for line in sheet.iter_rows()), strict=True))
    assert row["Kr"] == pytest.approx(0.2, abs=0.01) and row["free long waves / Hs"] is None


def test_a_damaged_result_is_none(tmp_path):
    folder = tmp_path / "tank" / nwt.POST_FOLDER
    folder.mkdir(parents=True)
    for text in ("", "[1]", '{"case": 1', '{"window": 3}', "null"):
        (folder / nwt.RESULT_FILE).write_text(text)
        assert nwt.read_result(tmp_path / "tank") is None


@pytest.mark.parametrize(
    ("wrong", "why"),
    [
        ({"start": 50, "end": 20}, "before it starts"),
        ({"depth": -1}, "depth"),
        ({"period": "two"}, "not a number"),
        ({"waves": "big"}, "auto, regular"),
        ({"view": "behind"}, "perspective"),
        ({"size": "1600"}, "1600x900"),
        ({"size": "99999x99999"}, "pixels"),
        ({"times": ["5:1"]}, "from:to:step"),
        ({"times": ["nan"]}, "time in seconds"),
        ({"figures": "exe"}, "png"),
    ],
)
def test_a_recipe_that_cannot_be(wrong, why):
    with pytest.raises(ValueError, match=why):
        Recipe.from_dict(wrong).check()


def test_recipes_written_by_hand():
    recipe = Recipe.from_dict({"gauges": "P1, P2", "times": 5}).check()
    assert recipe.gauges == ["P1", "P2"] and recipe.times == [5]
    with pytest.raises(ValueError):
        Recipe.from_dict([1])
    with pytest.raises(ValueError, match="200 at most"):
        nwt.picture_times(["0:end:0.01"], 60.0)


# ------------------------------------------------ what real runs brought
def test_no_number_when_the_gauges_do_not_show_the_waves(tmp_path):
    rng = np.random.default_rng(2)
    phase = {x: rng.uniform(0, 6) for x in (10, 13, 17, 22, 28)}
    size = {x: rng.uniform(0.02, 0.06) for x in phase}
    time = np.arange(0.0, 90.0, 0.05)
    folder = write_tank(
        tmp_path / "tank", ["B 92 2\nB 93 0.1 2.0"], time, tuple(phase),
        lambda x, t: size[x] * np.cos(phase[x] - np.pi * t),
    )  # fmt: skip
    result = analyse(folder)
    assert "Kr" not in result.reflection and result.reflection["misfit"] > nwt.MISFIT
    assert result.spurious == {} and result.row()["Kr"] is None
    assert any("no reflection given" in n for n in result.notes)


def test_more_waves_back_than_in_are_no_reflection(tmp_path):
    result = analyse(regular_tank(tmp_path / "tank", kr=1.6))
    assert "Kr" not in result.reflection
    assert any("more waves come back" in n for n in result.notes)
    # a wall: all of it comes back
    assert analyse(regular_tank(tmp_path / "wall", kr=1.0)).reflection["Kr"] == pytest.approx(
        1.0, abs=0.01
    )


@pytest.mark.parametrize("current", [0.6, -0.4])
def test_waves_on_a_current(tmp_path, current):
    """The reflected wave has another length than the incident one."""
    omega = np.pi
    ahead = nwt.doppler_wavenumber(omega, 1.0, current)
    behind = nwt.doppler_wavenumber(omega, 1.0, -current)
    assert (omega - current * ahead) ** 2 == pytest.approx(G * ahead * math.tanh(ahead))

    def eta(x, t):
        return 0.05 * np.cos(ahead * x - omega * t) + 0.01 * np.cos(-behind * x - omega * t)

    time, gauges = np.arange(0.0, 120.0, 0.05), (10, 10.7, 12, 15, 21, 30, 40)
    lines = ["B 92 2\nB 93 0.1 2.0", "B 510 1 3 0.0 0.0"]
    given = write_tank(
        tmp_path / "given", [*lines, f"B 514 1 0.0 {current} 0.0"], time, gauges, eta
    )
    result = analyse(given)
    assert result.reflection["Kr"] == pytest.approx(0.2, abs=0.005)
    assert result.reflection["current"] == pytest.approx(current, abs=0.01)
    # not given: found
    found = analyse(write_tank(tmp_path / "found", lines, time, gauges, eta)).reflection
    assert found["Kr"] == pytest.approx(0.2, abs=0.01)
    assert found["current"] == pytest.approx(current, abs=0.03)


def test_a_current_faster_than_the_waves_against_it(tmp_path):
    k = nwt.doppler_wavenumber(np.pi, 1.0, 1.2)
    assert math.isnan(nwt.doppler_wavenumber(np.pi, 1.0, -1.2))
    folder = write_tank(
        tmp_path / "ship", ["B 92 2\nB 93 0.1 2.0\nB 510 1 3 0 0\nB 514 1 0 1.2 0"],
        np.arange(0.0, 90.0, 0.05), (10, 15, 20, 25, 30, 35),
        lambda x, t: 0.05 * np.cos(k * x - np.pi * t),
    )  # fmt: skip
    result = analyse(folder)
    assert "Kr" not in result.reflection
    assert result.reflection["H_incident"] == pytest.approx(0.1, rel=0.01)
    assert any("against this current" in n for n in result.notes)


def test_a_current_brings_the_waves_sooner(tmp_path):
    k = nwt.doppler_wavenumber(np.pi, 1.0, 1.2)
    lines = ["B 92 2\nB 93 0.1 2.0\nB 510 1 3 0 0"]

    def run(name, more, end):
        return analyse(
            write_tank(
                tmp_path / name,
                [*lines, more],
                np.arange(0.0, end, 0.05),
                (20, 25, 30, 35, 40, 45),
                lambda x, t: 0.05 * np.cos(k * x - np.pi * t),
            )  # fmt: skip
        )

    # 45 m at 1.6 m/s and two periods: 32 s; with 1.2 m/s of current long before
    assert "H_incident" in run("with", "B 514 1 0 1.2 0", 27.0).reflection
    without = run("without", "", 27.0)
    assert without.reflection == {} and any("before the waves" in n for n in without.notes)


def test_the_height_lost_along_the_tank(tmp_path):
    k = float(wavenumber(0.5, 1.0)[0])
    rate = 0.03 / (2 * np.pi / k)  # 3 % per wave length
    folder = write_tank(
        tmp_path / "tank", ["B 92 2\nB 93 0.1 2.0"], np.arange(0.0, 120.0, 0.05),
        (10, 10.7, 12, 15, 21, 30, 45),
        lambda x, t: 0.05 * np.exp(-rate * (x - 10)) * np.cos(k * x - np.pi * t),
    )  # fmt: skip
    result = analyse(folder)
    assert result.reflection["Kr"] < 0.01
    assert result.reflection["decay"] == pytest.approx(0.03, abs=0.003)
    assert result.row()["height lost per wave length"] == pytest.approx(0.03, abs=0.003)


def test_waves_that_run_against_x(tmp_path):
    k = float(wavenumber(0.5, 1.0)[0])
    folder = write_tank(
        tmp_path / "tank", ["B 92 2\nB 93 0.1 2.0\nB 105 180 0 0"], np.arange(0.0, 90.0, 0.05),
        (10, 10.7, 12, 15, 21, 30),
        lambda x, t: 0.05 * np.cos(-k * x - np.pi * t) + 0.01 * np.cos(k * x - np.pi * t),
    )  # fmt: skip
    result = analyse(folder)
    assert result.reflection["Kr"] == pytest.approx(0.2, abs=0.005)
    # the figure's waves are along x again
    found = result.data["harmonics"]
    x = found["x"] - found["x"].min()
    total = sum(a * np.exp(1j * k * x) for a, k in found["fits"][1])
    assert np.allclose(total, found["amplitudes"][:, 1], atol=3e-4)


def test_oblique_and_short_crested_waves_get_spectra_only(tmp_path):
    folder = regular_tank(tmp_path / "tank")
    text = (folder / "ctrl.txt").read_text()
    for line, word in (("B 105 25 0 0", "25°"), ("B 130 1", "spreading")):
        (folder / "ctrl.txt").write_text(text + line + "\n")
        result = analyse(folder)
        assert result.reflection == {} and len(result.gauges) == 7
        assert any(word in n for n in result.notes)


def _with_a_body(folder):
    k = float(wavenumber(0.5, 1.0)[0])

    def eta(x, t):  # half of it reflected at a box at x = 20 to 22, still inside it
        if 20 < x < 22:
            return 0 * t
        if x > 22:
            return 0.02 * np.cos(k * x - np.pi * t + 0.7)
        return 0.05 * np.cos(k * x - np.pi * t) + 0.025 * np.cos(-k * x - np.pi * t)

    lines = ["B 92 2\nB 93 0.1 2.0", "X 10 1", "X 110 20 22 0 0.1 0.8 1.2"]
    return write_tank(
        folder, lines, np.arange(0.0, 90.0, 0.05), (10, 10.7, 12, 15, 21, 30, 31), eta
    )


def test_the_gauges_in_front_of_a_body(tmp_path):
    result = analyse(_with_a_body(tmp_path / "tank"))
    assert result.reflection["gauges"] == ["P1", "P2", "P3", "P4"]
    assert result.reflection["Kr"] == pytest.approx(0.5, abs=0.005)
    assert any("P5 left out: it is in the floating body" in n for n in result.notes)
    assert any("in front of the floating body at x = 20 m" in n for n in result.notes)
    assert [g["name"] for g in result.gauges if g["used"]] == ["P1", "P2", "P3", "P4"]


def test_one_gauge_on_either_side_of_a_body_is_not_a_pair(tmp_path):
    folder = write_tank(
        tmp_path / "tank", ["B 92 2\nB 93 0.1 2.0\nX 10 1\nX 110 20 22 0 0.1 0.8 1.2"],
        np.arange(0.0, 90.0, 0.05), (15, 30), lambda x, t: 0.05 * np.cos(1.13 * x - np.pi * t),
    )  # fmt: skip
    result = analyse(folder)
    assert "Kr" not in result.reflection
    assert any("only one gauge in front" in n for n in result.notes)


def test_the_gauges_before_a_slope(tmp_path):
    """The depth is that of the gauges, not the domain's."""
    k = float(wavenumber(0.5, 1.0)[0])
    folder = write_tank(
        tmp_path / "tank", ["B 92 2\nB 93 0.1 2.0"], np.arange(0.0, 90.0, 0.05),
        (10, 10.7, 12, 15, 24, 27, 35),
        lambda x, t: 0.05 * np.cos((k if x < 20 else 1.6 * k) * x - np.pi * t),
    )  # fmt: skip
    control = (folder / "control.txt").read_text()
    slope = "S 61 20 30 0 0.1 0 0.6\nS 10 30 60 0 0.1 0 0.6\n"
    (folder / "control.txt").write_text(control + slope)
    result = analyse(folder)
    assert result.reflection["gauges"] == ["P1", "P2", "P3", "P4"]
    assert result.reflection["Kr"] < 0.01 and result.depth == pytest.approx(1.0, abs=0.01)
    assert any("1 m deep" in n for n in result.notes)


def test_waves_that_have_not_settled(tmp_path):
    k = float(wavenumber(0.5, 1.0)[0])

    def tank(name, late):
        return write_tank(
            tmp_path / name, ["B 92 2\nB 93 0.1 2.0"], np.arange(0.0, 90.0, 0.05),
            (10, 10.7, 12, 15), lambda x, t: 0.05 * np.cos(k * x - np.pi * t)
            + np.where(t > 80, late, 0.005) * np.cos(-k * x - np.pi * t),
        )  # fmt: skip

    result = analyse(tank("grows", 0.012))
    assert result.reflection["Kr_halves"] == [
        pytest.approx(0.1, abs=0.01),
        pytest.approx(0.24, abs=0.01),
    ]
    assert result.reflection["Kr_spread"] == pytest.approx(0.14, abs=0.01)
    assert any("not settled" in n for n in result.notes)
    result = analyse(tank("jumps", 0.04))
    assert "Kr" not in result.reflection
    assert any("not steady" in n for n in result.notes)


def test_a_run_restarted_and_one_cut_off(tmp_path):
    folder = regular_tank(tmp_path / "tank")
    before = analyse(folder).reflection["Kr"]
    path = folder / "REEF3D_FNPF_WSF" / "REEF3D-FNPF-WSF-HG.dat"
    lines = path.read_text().splitlines()
    # restarted 200 values back: that part is there twice; the last line cut in a number
    path.write_text("\n".join([*lines[:1500], *lines[1300:], lines[-1][:1]]))
    gauge = nwt.read_gauges(folder)[0]
    assert (np.diff(gauge.time) > 0).all() and gauge.time.size > 2900
    assert analyse(folder).reflection["Kr"] == pytest.approx(before, abs=1e-3)


def test_another_period_than_in_ctrl_txt(tmp_path):
    k = float(wavenumber(1 / 1.6, 1.0)[0])
    folder = write_tank(
        tmp_path / "tank", ["B 92 2\nB 93 0.1 2.0"], np.arange(0.0, 90.0, 0.04),
        (10, 10.7, 12, 15), lambda x, t: 0.05 * np.cos(k * x - 2 * np.pi / 1.6 * t),
    )  # fmt: skip
    result = analyse(folder)
    assert result.period == pytest.approx(1.6, rel=0.003)
    assert result.reflection["Kr"] < 0.02
    assert any("waves of 1.6 s, not the 2 s" in n for n in result.notes)


def test_what_is_no_wave_train_says_why(tmp_path):
    folder = regular_tank(tmp_path / "tank")
    text = (folder / "ctrl.txt").read_text()
    for old, new, why in (
        ("B 90 1", "B 90 0", "switched off"),
        ("B 92 4", "B 92 9", "solitary"),
        ("B 93 0.1 2.0", "", "B 93 or B 91"),
    ):
        assert old in text
        (folder / "ctrl.txt").write_text(text.replace(old, new))
        with pytest.raises(ValueError, match=why):
            analyse(folder)
        # the period asked for: analysed all the same
        assert analyse(folder, Recipe(period=2.0)).reflection["Kr"] == pytest.approx(0.2, abs=0.01)


def test_a_sea_without_a_period_in_ctrl_txt(tmp_path):
    folder = irregular_tank(tmp_path / "sea")
    text = (folder / "ctrl.txt").read_text()
    (folder / "ctrl.txt").write_text(text.replace("B 92 31", "B 92 51").replace("B 93", "B 94 1 #"))
    result = analyse(folder)
    assert result.period == pytest.approx(2.0, rel=0.1) and not result.regular
    assert result.reflection["Kr"] == pytest.approx(0.1, abs=0.03)
    assert any("no wave period" in n for n in result.notes)


def test_a_sea_seen_by_gauges_that_do_not_belong_together(tmp_path):
    folder = irregular_tank(tmp_path / "sea")
    path = folder / "REEF3D_FNPF_WSF" / "REEF3D-FNPF-WSF-HG.dat"
    lines = path.read_text().splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith("time")) + 1
    rows = np.array([[float(v) for v in line.split()] for line in lines[head:]])
    for column in range(1, 8):  # each gauge at another time of the sea
        rows[:, column] = np.roll(rows[:, column], 371 * column)
    lines[head:] = ["\t".join(f"{v:.8g}" for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")
    result = analyse(folder)
    assert "Kr" not in result.reflection and result.reflection["misfit"] > nwt.MISFIT_SEA
    assert result.spurious == {}


def test_names_of_gauges_that_are_not_there(tmp_path):
    folder = regular_tank(tmp_path / "tank")
    with pytest.raises(ValueError, match="there: P1, P2"):
        analyse(folder, Recipe(gauges=["P1", "P12"]))
    assert analyse(folder, Recipe(gauges=["p1", "p3", "p5"])).reflection["gauges"] == [
        "P1", "P3", "P5",
    ]  # fmt: skip
