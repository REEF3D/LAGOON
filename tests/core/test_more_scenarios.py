# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The scenarios besides the wave flume and the open channel: every one with each of its
solvers writes files that pass the command catalogue and the input check, comes back
from its record line, and varies in a campaign; what it works out against the
formulas it names."""

import math

import numpy as np
import pytest

from lagoonviz.core.campaigns import Campaign, parameters
from lagoonviz.core.data.controlfile import Catalog, ControlFile
from lagoonviz.core.data.setup import read_setup
from lagoonviz.core.input_check import check_case
from lagoonviz.core.scenario_fields import FIELDS
from lagoonviz.core.scenarios import (
    GROUPS,
    SCENARIOS,
    ChannelPier,
    ChannelWeir,
    DamBreak,
    DecayTest,
    FloatingBox,
    IrregularWaves,
    PierScour,
    RiverReach,
    SolitaryWave,
    WavesOnBeach,
    WavesOnBreakwater,
    WavesOnPile,
    recorded_scenario,
    scenario,
)

G = 9.81
ALL = [(name, solver) for name, kind in SCENARIOS.items() for solver in kind.solvers]


@pytest.mark.parametrize("name,solver", ALL)
def test_every_scenario_makes_a_case_that_passes(name, solver, tmp_path):
    made = SCENARIOS[name](solver=solver, processes=2)
    folder = made.write(tmp_path / name)
    for file_name, program in (("control.txt", "divemesh"), ("ctrl.txt", "reef3d")):
        file = ControlFile.read(folder / file_name)
        problems = Catalog.load(program).check(file, solver if program == "reef3d" else "")
        assert not [p for p in problems if p.level in ("error", "warning")], problems
        for line in (folder / file_name).read_text().splitlines():
            assert line.startswith("//") or " // " in line  # each value apart from its comment
    report = check_case(folder)
    assert report.solver == solver
    assert [p.message for p in report.errors] == ["no grid: run DIVEMesh first"]
    assert not [p for p in report.problems if p.level == "warning"], report.text()
    assert not [f for f in made.findings() if f[0] != "note"], made.findings()
    assert recorded_scenario((folder / "ctrl.txt").read_text()) == made
    assert len(made.facts()) > 5 and made.run_time() > 0 and made.output_size() > 0
    # the set-up shows it: the domain, its gauges inside
    setup = read_setup(folder)
    low, high = setup.bounds()
    for values in setup.ctrl.all("P 51"):
        assert low[0] <= values[0] <= high[0] and low[1] <= values[1] <= high[1]
    assert not setup.notes


def test_the_lists_agree():
    assert [n for names in GROUPS.values() for n in names] == list(SCENARIOS)
    assert set(FIELDS) == set(SCENARIOS)
    for name, kind in SCENARIOS.items():
        asked = [f.name for f in FIELDS[name]]
        assert set(asked) <= set(kind.parameters()) and len(set(asked)) == len(asked)
        assert kind.key == name and kind.title and kind.description
        symbols = [f.symbol for f in FIELDS[name] if f.symbol]
        assert len(set(symbols)) == len(symbols), name  # (a run's name, a formula)
        for f in FIELDS[name]:
            value = getattr(kind(), f.name)
            assert (value in [n for n, _ in f.options]) if f.kind == "choice" else (
                f.kind == "bool" or f.low <= value <= f.high), (name, f.name)  # fmt: skip


def test_values_that_do_not_count():
    assert not IrregularWaves(spectrum="PM").uses("gamma") and IrregularWaves().uses("gamma")
    assert not DamBreak().uses("block") and DamBreak(width=0.3).uses("block")
    assert not SolitaryWave(solver="SFLOW").uses("layers")
    assert "B 88" not in IrregularWaves(spectrum="PM").files()["ctrl.txt"]


def test_a_solitary_wave():
    wave = SolitaryWave(depth=0.5, height=0.1, slope=20.0)
    assert wave.celerity == pytest.approx(math.sqrt(G * 0.6))
    # η at half its length from the crest: about 1 % of the height
    kappa = math.sqrt(0.75 * 0.1 / 0.5**3)
    assert 1.0 / math.cosh(kappa * wave.wavelength / 2) ** 2 == pytest.approx(0.01, rel=0.02)
    assert wave.breaks and not SolitaryWave(depth=0.5, height=0.01).breaks  # 0.818 cot^-10/9
    assert wave.run_up() == pytest.approx(0.5 * 0.918 * 0.2**0.606)
    assert wave.top() > 0.5 + wave.run_up()
    level = SolitaryWave(slope=0.0).files()
    assert "S 61" not in level["control.txt"] and "B 99 1" in level["ctrl.txt"]
    assert any(level == "error" for level, _ in SolitaryWave(height=0.45).findings())


def test_a_solitary_wave_in_fnpf(tmp_path):
    """The third-order wave with its own length, the active beach; what REEF3D it needs."""
    level = SolitaryWave(solver="FNPF", slope=0.0)
    ctrl = ControlFile("ctrl.txt", level.files()["ctrl.txt"])
    assert ctrl.int("B 92", 0) == 10 and ctrl.int("B 99", 0) == 4 and ctrl.value("N 47") == 0.5
    assert any("REEF3D later" in text for _, text in level.findings())
    assert "A 343 1" in SolitaryWave(solver="FNPF").files()["ctrl.txt"]  # up the slope
    folder = level.write(tmp_path / "flume")
    problems = {f.where: f.level for f in check_case(folder).problems if f.level != "error"}
    assert problems.get("B 92") == "note" and not {"B 99", "B 91"} & set(problems)
    path = folder / "ctrl.txt"
    length = f"{ctrl.values('B 91')[1]:g}"
    text = path.read_text().replace("B 99 4", "B 99 1").replace(length, f"{2 * float(length):g}")
    path.write_text(text)
    problems = {f.where: f.level for f in check_case(folder).problems}
    assert problems.get("B 99") == "warning" and problems.get("B 91") == "warning"


def test_waves_on_a_beach():
    beach = WavesOnBeach(depth=0.5, height=0.1, period=2.5, slope=20.0)
    assert beach.iribarren == pytest.approx(0.05 / math.sqrt(0.1 / (G * 2.5**2 / 2 / math.pi)))
    assert beach.breaker() == "spilling" and WavesOnBeach(slope=8.0).breaker() == "plunging"
    file = ControlFile("control.txt", beach.files()["control.txt"])
    xs, xe, *_y, z0, z1 = file.values("S 61")
    assert (xe - xs) / (z1 - z0) == pytest.approx(20.0, rel=1e-3)
    assert z1 >= 0.5 + beach.run_up() and xe >= file.values("B 10")[1]


def test_waves_on_a_pile():
    pile = WavesOnPile(depth=0.5, height=0.08, period=1.5, diameter=0.3)
    k = 2 * math.pi / pile.wavelength
    inertia = 2.0 * 1000 * math.pi / 4 * 0.3**2 * G * 0.04 * math.tanh(k * 0.5)
    assert pile.expected_force()[0] == pytest.approx(inertia)
    x, y = pile.centre()
    ctrl = ControlFile("ctrl.txt", pile.files()["ctrl.txt"])
    x0, x1, y0, y1, *_ = ctrl.values("P 81")
    assert x0 < x - 0.15 and x1 > x + 0.15 and y0 < y - 0.15 and y1 > y + 0.15
    fine = WavesOnPile(solver="CFD")
    ctrl = ControlFile("ctrl.txt", fine.files()["ctrl.txt"])
    box = ctrl.values("G 15")
    assert ctrl.int("G 1") == 1 and box[0] < fine.centre()[0] - 0.3 < fine.centre()[0] < box[1]
    assert any("fifth" in text for _, text in pile.with_values(width=1.0).findings())


def test_a_breakwater(tmp_path):
    one = WavesOnBreakwater()
    toe, a, b, heel = one.corners()
    assert b - a == pytest.approx(0.3, abs=1e-3) and heel - toe == pytest.approx(
        0.3 + 3 * 0.65, abs=1e-3
    )
    gauges = [x for x, _ in one.gauges()]
    assert all(gauges[k - 1] < toe for k in one.reflection_gauges()) and gauges[-1] > heel
    marks = read_setup(one.write(tmp_path / "b")).marks()
    assert len([m for m in marks if m.group == "structures"]) == 3
    assert "error" in dict(one.with_values(crest=10.0).findings())


def test_a_weir():
    weir = ChannelWeir(discharge=0.2, width=1.0, height=0.3, depth=0.35)
    critical = (0.2**2 / G) ** (1 / 3)
    assert weir.head == pytest.approx(1.5 * critical) and not weir.drowned
    level = weir.level_before()  # its energy: the crest plus the head
    assert level + (0.2 / level) ** 2 / (2 * G) == pytest.approx(0.3 + 1.5 * critical, abs=1e-6)
    assert ChannelWeir(depth=0.6).drowned
    assert weir.grid().domain[5] > level


def test_a_pier_closing_the_channel():
    assert any(level == "error" for level, _ in ChannelPier(diameter=2.0).findings())
    assert any("critical" in t for _, t in ChannelPier(discharge=0.8, diameter=1.2).findings())


def test_a_river(tmp_path):
    river = RiverReach(length=400.0, bend=200.0, swing=20.0, width=10.0, discharge=20.0)
    h = river.normal_depth()
    area = (10.0 + 2.0 * h) * h
    radius = area / (10.0 + 2.0 * h * math.sqrt(5.0))
    n = 0.05 ** (1 / 6) / 20.0  # as SFLOW takes Manning's n from ks
    slope = 0.001 / river.sinuosity()
    assert 20.0 == pytest.approx(area * radius ** (2 / 3) * math.sqrt(slope) / n, rel=1e-6)
    assert 1.0 < river.sinuosity() < 1.3
    folder = river.write(tmp_path / "river")
    points = np.loadtxt(folder / "geo.dat")
    xs, xe, ys, ye, *_ = river.grid().domain
    assert points[:, 0].min() < xs and points[:, 0].max() > xe
    assert points[:, 1].min() < ys and points[:, 1].max() > ye
    # the bed falls to 0 at the outflow, the valley floor lies the banks' height above
    outflow = points[np.isclose(points[:, 0], xe, atol=1e-6)]
    assert outflow[:, 2].min() == pytest.approx(0.0, abs=1e-9)
    assert outflow[:, 2].max() == pytest.approx(river.bank)
    # a gauge stands over the river's bed in the bends
    for x, y in river.gauges():
        assert river.bed(x, y) == pytest.approx(0.001 * (400.0 - x), abs=1e-6)
    assert read_setup(folder).bed_raster() is not None
    assert any("floods" in t for _, t in river.with_values(discharge=300.0).findings())


def vary(campaign, values):
    for label in values:
        campaign.add_column(label)
    campaign.combine(values)


def test_campaigns_of_them(tmp_path):
    folder = WavesOnBreakwater().write(tmp_path / "mound")
    keys = {p.label: p for p in parameters(folder)}
    assert "Porosity" in keys and "Crest above the water" in keys
    campaign = Campaign(folder, "mounds")
    vary(campaign, {"Crest above the water": "-0.1, 0.1", "Stone size d50": "0.03, 0.06"})
    assert not campaign.problems() and not campaign.check(3).errors
    runs = campaign.create()
    assert len(runs) == 4
    first = ControlFile.read(runs[0] / "ctrl.txt")
    assert first.values("B 201")[1] == 0.03 and first.values("B 210")[5] == pytest.approx(0.4)

    sea = IrregularWaves().write(tmp_path / "sea")
    spectrum = next(p for p in parameters(sea) if p.label == "Spectrum")
    assert spectrum.kind == "choice" and spectrum.options == ("JONSWAP", "PM")
    campaign = Campaign(sea, "seas")
    vary(campaign, {"Spectrum": "JONSWAP, PM", "Seed": "1, 2"})
    runs = campaign.create()
    assert [ControlFile.read(r / "ctrl.txt").int("B 85") for r in runs] == [2, 2, 1, 1]


def test_a_campaign_of_rivers_makes_each_its_bed(tmp_path):
    river = RiverReach(length=200.0, bend=100.0, swing=10.0, width=10.0, discharge=10.0)
    folder = river.write(tmp_path / "river")
    campaign = Campaign(folder, "falls")
    vary(campaign, {"Fall of the valley": "0.0005, 0.002"})
    runs = campaign.create()
    tops = [np.loadtxt(run / "geo.dat")[:, 2].max() for run in runs]
    assert tops[1] - tops[0] == pytest.approx(0.0015 * 200, rel=0.05)
    # a bed of one's own stays in every run
    own = (folder / "geo.dat").read_text().replace("\n", " \n", 1)
    (folder / "geo.dat").write_text(own)
    campaign = Campaign(folder, "own")
    vary(campaign, {"Discharge": "10, 20"})
    assert all((run / "geo.dat").read_text() == own for run in campaign.create())


def test_what_a_scenario_suggests_makes_a_campaign(tmp_path):
    for name, kind in SCENARIOS.items():
        for solver in kind.solvers:
            made = kind(solver=solver)
            for number, (title, values) in enumerate(made.suggested()):
                folder = made.write(tmp_path / f"{name}_{solver}_{number}")
                campaign = Campaign(folder)
                for parameter in values:
                    campaign.add_column(parameter)
                assert title and campaign.combine(values) >= 3
                assert not campaign.problems()
                assert not campaign.check(0).errors, (name, solver, campaign.check(0).errors)


def test_floating_boxes():
    box = FloatingBox(solver="NHFLOW")
    ctrl = ControlFile("ctrl.txt", box.files()["ctrl.txt"])
    x0, x1, _y0, y1, z0, z1 = ctrl.values("X 110")
    assert x1 - x0 == pytest.approx(box.length) and z1 - z0 == pytest.approx(box.box_height)
    assert box.depth - z0 == pytest.approx(box.draft)
    # it floats at that draft, and the springs hold it at the period asked for
    assert ctrl.value("X 21") * (z1 - z0) == pytest.approx(1000 * box.draft, rel=1e-3)
    springs = ctrl.all("X 312")
    assert [s[1] for s in springs] == pytest.approx([x0, x1])
    assert all(s[4] == s[5] == box.depth and s[7] > 0 for s in springs)
    stiffness = sum(s[6] for s in springs) / y1
    mass = 1.5 * 1000 * box.length * box.draft
    assert 2 * math.pi * math.sqrt(mass / stiffness) == pytest.approx(box.surge_period, rel=0.01)
    near = FloatingBox(period=box.pitch_period)
    assert any("natural period in pitch" in text for _l, text in near.findings())
    assert FloatingBox(box_height=1.5, draft=0.1).findings()[-1][0] == "error"  # turns over
    turned = DecayTest(motion="pitch", offset=5.0)
    ctrl = ControlFile("ctrl.txt", turned.files()["ctrl.txt"])
    assert ctrl.values("X 11") == [0, 0, 0, 0, 1, 0] and ctrl.values("X 101") == [0, 5, 0]
    assert DecayTest(offset=0.0).findings()[0][0] == "error"


def test_scour():
    pier = PierScour()
    assert 0.4 < pier.shields / pier.critical_shields < 1.0  # clear water
    # Soulsby's curve: about 0.03 for 1 mm sand, 0.055 for gravel
    assert pier.critical_shields == pytest.approx(0.032, abs=0.003)
    assert PierScour(grain=30.0).critical_shields == pytest.approx(0.055, abs=0.002)
    control = ControlFile("control.txt", pier.files()["control.txt"])
    ctrl = ControlFile("ctrl.txt", pier.files()["ctrl.txt"])
    assert control.values("B 10")[4] <= -pier.expected_scour  # sand to dig in
    assert ctrl.value("S 57") == 0.0 and ctrl.value("S 19") == 7200
    assert ctrl.value("B 50") == pytest.approx(3 * ctrl.value("S 20"))
    wide = ControlFile("ctrl.txt", PierScour(diameter=0.5, length=3.0).files()["ctrl.txt"])
    assert all(0 < x < 3.0 for x, _y in wide.all("P 51"))


def test_an_empty_case_is_still_water():
    made = scenario("empty_tank", solver="CFD", length=4.0, depth=0.5, air=0.3)
    grid = made.grid()
    assert grid.cube == 0.025 and grid.domain[5] == pytest.approx(0.8) and grid.cells[1] == 1
    text = made.files()["ctrl.txt"]
    assert "B 90" not in text and "F 60 0.5 " in text and "I 12 1 " in text
    wide = scenario("empty_tank", solver="NHFLOW", width=2.0, cell=0.1, layers=6)
    assert wide.grid().cells == (100, 20, 6) and "C 12 21 " in wide.files()["control.txt"]
    assert not wide.uses("air") and made.uses("air")
    assert scenario("empty_tank", cell=20.0).findings()[0][0] == "error"
