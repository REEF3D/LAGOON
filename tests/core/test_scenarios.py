# Architect: Hans Bihs
"""New cases from a scenario (lagoonviz.core.scenarios): the numbers a wave flume and
an open channel work out, the files they write (read by LAGOON's set-up and passed
by its input check as they are), and the input check's rules on any case."""

import math

import pytest

from lagoonviz.core.data.controlfile import Catalog, ControlFile
from lagoonviz.core.data.setup import read_setup
from lagoonviz.core.input_check import check_case
from lagoonviz.core.scenarios import (
    RULES,
    OpenChannel,
    WaveFlume,
    breaking_height,
    group_velocity,
    scenario,
    wave_theory,
    wavelength,
    wavenumber,
)

G = 9.81


def test_the_dispersion_relation():
    for period, depth in ((2.0, 1.0), (8.0, 20.0), (1.0, 0.1), (12.0, 500.0)):
        k = wavenumber(period, depth)
        omega = 2 * math.pi / period
        assert omega**2 == pytest.approx(G * k * math.tanh(k * depth), rel=1e-12)
    # deep and shallow water limits
    assert wavelength(2.0, 100.0) == pytest.approx(G * 4.0 / (2 * math.pi), rel=1e-9)
    assert wavelength(60.0, 0.5) == pytest.approx(60.0 * math.sqrt(G * 0.5), rel=2e-3)
    assert group_velocity(2.0, 100.0) == pytest.approx(0.5 * G * 2.0 / (2 * math.pi), rel=1e-6)
    assert group_velocity(60.0, 0.5) == pytest.approx(math.sqrt(G * 0.5), rel=2e-3)
    # Miche: 0.142 L in deep water, about 0.89 d in shallow water
    assert breaking_height(2.0, 100.0) == pytest.approx(0.142 * wavelength(2.0, 100.0))
    assert breaking_height(60.0, 0.5) / 0.5 == pytest.approx(0.89, abs=0.01)


def test_the_wave_theory():
    assert wave_theory(0.01, 2.0, 1.0) == 2  # low: linear
    assert wave_theory(0.1, 2.0, 1.0) == 4  # H/L 0.019: 2nd-order Stokes
    assert wave_theory(0.3, 2.0, 2.0) == 5  # steep: 5th-order Stokes
    assert wave_theory(0.1, 6.0, 0.5) == 8  # long, shallow: cnoidal


def _files_check(folder, solver):
    """Each file passes the command catalog; the input check finds only the missing
    grid (DIVEMesh has not run) and notes, no warnings."""
    for name, program in (("control.txt", "divemesh"), ("ctrl.txt", "reef3d")):
        file = ControlFile.read(folder / name)
        problems = Catalog.load(program).check(file, solver if name == "ctrl.txt" else "")
        assert not [p for p in problems if p.level == "error"], (name, problems)
    report = check_case(folder)
    assert report.solver == solver
    assert [p.message for p in report.errors] == ["no grid: run DIVEMesh first"]
    assert not [p for p in report.problems if p.level == "warning"], report.text()
    return report


@pytest.mark.parametrize("solver", ["FNPF", "NHFLOW", "CFD"])
def test_a_wave_flume(tmp_path, solver):
    flume = WaveFlume(solver=solver, depth=0.5, height=0.05, period=1.5)
    length = wavelength(1.5, 0.5)
    facts = dict(flume.facts())
    assert facts["Wavelength"].startswith(f"{length:.3g} m")
    assert "2nd-order Stokes" in facts["Wave theory"]
    assert not flume.findings()
    folder = flume.write(tmp_path / "flume")
    setup = read_setup(folder)
    xs, xe, ys, ye, zs, ze = setup.domain
    assert xs == 0 and xe == pytest.approx(7 * length, rel=0.02)
    assert setup.sides == {1: 6, 2: 3, 3: 3, 4: 7, 5: 21, 6: 3}
    assert setup.cells[1] == 1  # 2D: one cell across
    assert setup.ctrl.int("A 10") == {"FNPF": 3, "NHFLOW": 5, "CFD": 6}[solver]
    assert setup.ctrl.values("B 93") == [0.05, 1.5]
    generation, beach = setup.ctrl.values("B 96")
    assert generation == pytest.approx(length, rel=0.01)
    assert beach == pytest.approx(2 * length, rel=0.01)
    if solver == "CFD":
        assert ze > 0.5 and setup.ctrl.value("F 60") == 0.5
    else:
        assert ze == 0.5 and setup.cells[2] == 10
    # three gauges along the test section, and the theory's wave at them
    gauges = setup.ctrl.all("P 51")
    assert len(gauges) == 3 and len(setup.ctrl.all("P 50")) == 3
    assert all(generation < x < xe - beach for x, _y in gauges)
    report = _files_check(folder, solver)
    facts = dict(report.facts)
    assert "L 2.83 m" in facts["Waves"]
    # the files are not written over
    with pytest.raises(FileExistsError):
        flume.write(folder)


def test_a_flume_the_check_finds_wanting(tmp_path):
    folder = WaveFlume(solver="NHFLOW", resolution=12).write(tmp_path / "coarse")
    ctrl = folder / "ctrl.txt"
    text = ctrl.read_text().replace("B 96 5.22 10.4", "B 96 2.0 4.0")
    ctrl.write_text(text)
    report = check_case(folder)
    found = [(p.level, p.where, p.message) for p in report.problems]
    assert any(lv == "warning" and "12 cells per wavelength" in m for lv, _w, m in found)
    assert any(lv == "warning" and "generation zone is 2 m" in m for lv, _w, m in found)
    assert any(lv == "warning" and "beach is 4 m" in m for lv, _w, m in found)


def test_a_breaking_wave():
    flume = WaveFlume(depth=0.5, height=0.45, period=3.0)
    assert any(level == "error" and "breaks" in text for level, text in flume.findings())
    near = WaveFlume(depth=1.0, height=0.85 * breaking_height(2.0, 1.0), period=2.0)
    assert [level for level, _t in near.findings()] == ["warning"]


@pytest.mark.parametrize("solver", ["NHFLOW", "CFD"])
def test_an_open_channel(tmp_path, solver):
    channel = OpenChannel(
        solver=solver, discharge=0.1, width=0.5, depth=0.25, length=5.0, roughness=0.001
    )
    assert channel.velocity == pytest.approx(0.8)
    assert channel.froude == pytest.approx(0.8 / math.sqrt(G * 0.25))
    assert channel.critical_depth == pytest.approx((0.2**2 / G) ** (1 / 3))
    folder = channel.write(tmp_path / "channel")
    setup = read_setup(folder)
    assert setup.sides == {1: 1, 2: 3, 3: 3, 4: 2, 5: 21, 6: 3}
    # 2D: the discharge of the slice, the same velocity
    width = setup.domain[3] - setup.domain[2]
    assert setup.ctrl.value("W 10") == pytest.approx(0.1 / 0.5 * width, rel=1e-4)
    assert setup.ctrl.int("B 60") == 1 and setup.ctrl.value("F 62") == 0.25
    report = _files_check(folder, solver)
    assert "0.8 m/s at 0.25 m deep, Froude 0.51" in dict(report.facts)["Open channel"]
    # supercritical: said so, before and after
    fast = channel.with_values(discharge=0.2)
    assert any("supercritical" in text for _l, text in fast.findings())
    folder = fast.write(tmp_path / "fast")
    assert any("supercritical" in p.message for p in check_case(folder).problems)


def test_a_channel_with_its_walls(tmp_path):
    channel = OpenChannel(solver="CFD", discharge=0.1, width=0.4, depth=0.3, length=3.0)
    channel = channel.with_values(two_d=False)
    folder = channel.write(tmp_path / "walls")
    setup = read_setup(folder)
    assert setup.sides[2] == setup.sides[3] == 21  # the side walls
    assert setup.ctrl.value("W 10") == pytest.approx(0.1)
    assert not [lv for lv, _t in channel.findings() if lv in ("error", "warning")]
    # run too short to be steady
    short = channel.with_values(duration=5.0)
    assert any("not be steady" in text for _l, text in short.findings())


def test_the_rules_are_met_by_the_defaults():
    for name in ("wave_flume", "open_channel"):
        for solver in scenario(name).solvers:
            made = scenario(name, solver=solver)
            assert not [lv for lv, _t in made.findings() if lv != "note"], (name, solver)
    assert RULES["beach"][1] == 2.0


def test_a_solitary_wave_has_no_wave_check(tmp_path):
    """B 92 9 (solitary): its period is a dummy value, nothing is worked out of it."""
    folder = WaveFlume().write(tmp_path / "solitary")
    ctrl = folder / "ctrl.txt"
    ctrl.write_text(ctrl.read_text().replace("B 92 4 ", "B 92 9 "))
    report = check_case(folder)
    assert "Waves" not in dict(report.facts)


def test_the_session_starts_it(tmp_path):
    from lagoonviz.core import Session

    s = Session()
    case = s.new_case_from_scenario("open_channel", tmp_path / "c", solver="CFD", depth=0.4)
    assert s.scene.mode == "setup"
    assert s.data.case_setup(case).solver == "CFD"
    assert (tmp_path / "c" / "control.txt").is_file()
