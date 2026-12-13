"""The CORAL builder's other kinds: a floating turbine (from OpenFAST's files with
HydroDyn's WAMIT files and MoorDyn), a turbine on a jacket, a wave energy
converter, boats in their berths (from the Schilksee tables); each written,
read back, checked, drawn, put into a case with its files, and run by CORAL."""

import pytest

from lagoonviz.core import Session
from lagoonviz.core.coral import KINDS, TITLES, load, run
from lagoonviz.core.coral.boats import from_berths
from lagoonviz.core.coral.importers import import_turbine

CONTROL = "C 11 6\nC 14 2\nB 1 2.0\nB 10 0.0 800.0 0.0 400.0 0.0 60.0\nM 10 1\n"
CTRL = "A 10 3\nF 60 50.0\nN 41 200.0\n"


def lines(text, word):
    return [line for line in text.splitlines() if line.split()[:1] == [word]]


@pytest.mark.parametrize("kind", ["monopile", "floating", "jacket", "wec", "boats"])
def test_each_kind_is_written_read_back_and_drawn(kind):
    model = KINDS[kind].example()
    assert kind in TITLES
    text = model.text(f1=0.3) if kind == "monopile" else model.text()
    back = load(text)
    assert type(back) is type(model) and back == model and back.kind == kind
    assert model.outline().shape[1:] == (2, 3)
    standalone = (
        model.text(f1=0.3, standalone=True) if kind == "monopile" else model.text(standalone=True)
    )
    assert "fluid_coupling" not in standalone
    if kind != "boats":  # the boats' example needs its hull's database
        assert not [f for f in model.check() if f.level == "error"], model.check()


def floating_files(folder):
    """A floater in OpenFAST's files: the .fst, ElastoDyn with its platform and
    tower, HydroDyn with WAMIT's files, MoorDyn with three lines."""
    (folder / "f.fst").write_text(
        '"f_ED.dat"  EDFile  - ElastoDyn\n"none"  SubFile  - SubDyn\n'
        '"f_HD.dat"  HydroFile  - HydroDyn\n3  CompMooring  - MoorDyn\n'
        '"f_MD.dat"  MooringFile  - MoorDyn\n0  CompAero  - none\n'
    )
    (folder / "f_ED.dat").write_text(
        "------- ELASTODYN\n80.0  TowerHt  - top\n10.0  TowerBsHt  - base\n"
        "1.0e7  PtfmMass  - platform\n-12.0  PtfmCMzt  - cm\n5.0e9  PtfmRIner  - roll\n"
        "5.0e9  PtfmPIner  - pitch\n8.0e9  PtfmYIner  - yaw\n300000  NacMass  - nacelle\n"
        '"f_tower.dat"  TwrFile  - tower\n'
    )
    (folder / "f_tower.dat").write_text(
        "---------------------- DISTRIBUTED TOWER PROPERTIES ----\n"
        "HtFract TMassDen TwFAStif TwSSStif\n(-) (kg/m) (Nm^2) (Nm^2)\n"
        "0.0 5000 5.0e11 5.0e11\n1.0 3000 2.0e11 2.0e11\n"
    )
    (folder / "Hydro").mkdir()
    for ext in (".1", ".3", ".hst"):
        (folder / "Hydro" / f"semi{ext}").write_text(f"WAMIT {ext}\n")
    (folder / "f_HD.dat").write_text(
        '"Hydro/semi"  PotFile  - root\n1  WAMITULEN  - L\n12000.0  PtfmVol0  - V\n'
        + "".join(
            " ".join(
                "%g" % (1e5 * (i + 1) if i == j else (5.0 if (i, j) == (0, 4) else 0.0))
                for j in range(6)
            )
            + ("  AddBQuad  - drag\n" if i == 0 else "\n")
            for i in range(6)
        )
    )
    (folder / "f_MD.dat").write_text(
        "--------------------- MoorDyn Input File\n"
        "----------------------- LINE TYPES ------\n"
        "Name Diam MassDen EA BA/-zeta EI Cd Ca CdAx CaAx\n"
        "(-) (m) (kg/m) (N) (N-s/-) (-) (-) (-) (-) (-)\n"
        "chain 0.2 300 2.0E+09 -1.0 0 1.5 0.9 0.3 0.2\n"
        "---------------------- POINTS -----\nID Type X Y Z M V CdA CA\n"
        "(-) (-) (m) (m) (m) (kg) (m^3) (m^2) (-)\n"
        "1 Vessel -40 0 -15 0 0 0 0\n2 Fixed -600 0 -150 0 0 0 0\n"
        "3 Vessel 20 34.64 -15 0 0 0 0\n4 Fixed 300 519.6 -150 0 0 0 0\n"
        "5 Vessel 20 -34.64 -15 0 0 0 0\n6 Fixed 300 -519.6 -150 0 0 0 0\n"
        "---------------------- LINES -----\nID LineType AttachA AttachB UnstrLen NumSegs Outputs\n"
        "(-) (-) (-) (-) (m) (-) (-)\n"
        "1 chain 2 1 620 30 -\n2 chain 4 3 620 30 -\n3 chain 6 5 620 30 -\n"
        "---------------------- SOLVER OPTIONS ----\n2.0e6  kbot  - k\n"
    )
    return folder / "f.fst"


def test_a_floating_turbine_from_openfast(tmp_path):
    model, notes = import_turbine(floating_files(tmp_path))
    assert model.kind == "floating" and model.water_depth == 150.0  # the anchors' depth
    h = model.hull
    assert (h.mass, h.cog_z, h.Izz, h.volume, h.database) == (1.0e7, -12.0, 8.0e9, 12000.0, "wamit")
    assert h.path.endswith("Hydro/semi") and h.drag[0] == 1e5 and h.drag[5] == 6e5
    assert any("off-diagonal" in n for n in notes)
    m = model.moorings
    assert (
        len(m.lines) == 3 and m.lines[0].az == -150 and m.lines[0].fx == -40 and m.lines[0].L == 620
    )
    assert (m.type.d, m.type.mass, m.type.EA, m.type.Cdn) == (0.2, 300, 2.0e9, 1.5) and m.nseg == 30
    assert m.kb == 2.0e6
    text = model.text()
    assert f"hydro fowt_h wamit {h.path} ulen 1" in text and "volume 1 12000" in text
    assert "excitation fluid" in text  # REEF3D's waves at the platform
    assert len(lines(text, "mooring")) == 3 and "end1 fowt_ptfm" in text
    assert not [f for f in model.check() if f.level == "error"]
    # in a case: the WAMIT files copied beside coral.txt, the anchors on the case's seabed
    case = tmp_path / "case"
    case.mkdir()
    (case / "control.txt").write_text(CONTROL)
    (case / "ctrl.txt").write_text(CTRL)
    session = Session()
    session.open_case(case)
    notes = session.place_coral(model)
    assert model.water_depth == 50.0 and model.moorings.lines[0].az == -50.0
    assert any("anchors moved" in n for n in notes)
    session.set_coral_model(model)
    assert sorted(p.name for p in (case / "coral_files").iterdir()) == [
        "semi.1",
        "semi.3",
        "semi.hst",
    ]
    stored = session.coral_model()
    assert stored.hull.path == "coral_files/semi"
    assert "wamit coral_files/semi ulen 1" in session.coral_text()


def test_a_jacket(tmp_path):
    model = KINDS["jacket"].example()
    model.superelement = 10
    text = model.text()
    jacket = [m for m in lines(text, "member") if "_tower" not in m.split()[1]]
    assert len(jacket) == len(model.members()) == 4 * 5 + 4 * 4 * 2  # legs, X braces
    assert sum(" end1 ground" in m for m in jacket) == 4 + 8 and "end2 jkt_tp" in text
    assert lines(text, "superelement")[0].split()[1] == "jkt_se"
    model.superelement = 0
    assert not lines(model.text(), "superelement")
    model.legs = 3
    assert len([m for m in model.members() if "_leg" in m[0]]) == 3 * 5
    notes = model.fit_depth(40.0)
    assert model.levels[0] == -40.0 and notes
    model.levels = [-40.0, -10.0, -20.0]
    assert any(f.where == "jacket" and f.level == "error" for f in model.check())


def test_a_wave_energy_converter():
    model = KINDS["wec"].example()
    text = model.text()
    assert "panel cylinder 0.15 0.15" in text and "joint wec_heave prismatic" in text
    assert "pto wec_pto joint wec_heave c 40" in text
    assert "spring wec_tether" in text and "T0 15 tension_only" in text
    assert model.float_mass == pytest.approx(1000 * model.volume - 15 / 9.81)
    model.tuning, model.tune_T = "reactive", 1.2
    assert "tune reactive T 1.2 hydro wec_h mode 3" in model.text()
    model.motion = "free"
    assert "pto wec_pto a ground 0 0 -1 b wec_float 0 0 -0.15" in model.text()
    model.pretension = 1000.0
    assert any(f.where == "float" for f in model.check())


def test_boats_from_the_berth_tables(tmp_path):
    (tmp_path / "hulls.csv").write_text(
        "# id,L,B,stl,x,mass,cx,cy,cz0,cz,Ixx,Iyy,Izz\n"
        "1,10.0,3.4,hull_L100.stl,0,9422,0.2,0,0,0.3,11271,58886,63691\n"
    )
    (tmp_path / "hull_L100.db").write_text("coral_hydro_db 1\n")
    (tmp_path / "berths.csv").write_text(
        "# boat,hull,x,y,z,heading,x,bow,cleat1 x,y,cleat2 x,y,pile1 x,y,pile2 x,y\n"
        "7,1,100.0,50.0,0,90.0,0,1,98.8,57.5,101.2,57.5,97.5,43.0,102.5,43.0\n"
    )
    model, notes = from_berths(tmp_path / "berths.csv")
    assert notes[0].startswith("1 boats of 1 hull types, 4 ropes")
    assert model.boats[0].name == "b7" and model.boats[0].heading == 90.0
    assert [r.floating for r in model.ropes] == [True, True, False, False]
    assert model.ropes[0].gz == 0.5 and model.ropes[2].gz == 1.0
    assert not [f for f in model.check() if f.level == "error"]
    text = model.text()
    springs = lines(text, "spring")
    assert len(springs) == 4 and springs[0].endswith(" float") and "tension_only" in springs[2]
    words = springs[0].split()
    k, length = float(words[words.index("k") + 1]), float(words[words.index("L0") + 1])
    assert k == pytest.approx(model.EA / length, rel=1e-4)
    hydro = lines(text, "hydro")[0]
    assert (
        "at 100.0000 50.0000 0 rotz 90.0000" in hydro
        and "excitation fluid kernel_wmax 2.5" in hydro
    )
    model.break_load = 45e3
    assert "break_tension 45000" in model.text()
    assert model.files() == [str(tmp_path / "hull_L100.db")]


@pytest.mark.skipif(not run.find_coral(), reason="no CORAL program")
@pytest.mark.parametrize(
    "kind, direction, low, high",
    [("jacket", "x", 0.35, 0.37), ("floating", "x", 1 / 130, 1 / 115), ("wec", "z", 1.1, 1.3)],
)
def test_coral_runs_the_kinds(kind, direction, low, high):
    check = run.check_model(KINDS[kind].example())
    assert check.ok, check.error or check.static
    first = next(m for m in check.modes if m.direction == direction)
    assert low < first.frequency < high
