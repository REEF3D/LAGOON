"""The CORAL tab of the set-up: a turbine on a monopile made, changed field by field
(each change coral.txt at once, one undo step), imported from OpenFAST's files,
checked with CORAL, removed."""

import pytest
from coral_fixtures import fake_coral, openfast_files, openfast_jacket_files
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QToolButton

from lagoonviz.core import Session
from lagoonviz.gui.main_window import MainWindow

CONTROL = "C 11 6\nC 14 2\nB 1 1.0\nB 10 0.0 400.0 0.0 1.0 0.0 50.0\nM 10 1\n"
CTRL = "A 10 3\nF 60 40.0\nN 41 300.0\n"


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    return win


@pytest.fixture
def tab(window, tmp_path):
    case = tmp_path / "flume"
    case.mkdir()
    (case / "control.txt").write_text(CONTROL)
    (case / "ctrl.txt").write_text(CTRL)
    window.open_case(case)
    panel = window.setup_panel
    panel.show_tool(panel.coral_tab)
    return panel.coral_tab


def _type(field, text):
    field.setText(text)
    field.editingFinished.emit()


def test_a_turbine_is_made_and_changed_field_by_field(window, tab, tmp_path):
    session, folder = tab.session, tmp_path / "flume"
    assert window.setup_panel.guided.current_node() == "modules.coral"
    assert "no coral.txt" in tab.note.text() and not tab.boxes["pile"].isVisible()
    tab.new_turbine()
    assert (folder / "coral.txt").is_file() and tab.boxes["pile"].isVisible()
    assert tab._fields["water_depth"].text() == "40" and tab._fields["x"].text() == "200"
    assert "Hz" in tab.result.text() and "RNA 350 t" in tab.result.text()
    assert session.input_file("ctrl.txt", tab.case_id).int("Z 40") == 1
    # a field: the RNA's mass in tonnes
    _type(tab._fields["rna.mass"], "500")
    assert session.coral_model().rna.mass == 500000
    # a station's wall in millimetres
    tab.pile_table.item(0, 2).setText("70")
    assert session.coral_model().pile[0].t == pytest.approx(0.07)
    # on sand the pile must reach into the soil: said
    tab.foundation_box.setCurrentIndex(tab.foundation_box.findData("sand"))
    assert session.coral_model().foundation.kind == "sand"
    assert "error" in tab.findings.text() and tab.soil_form.rowCount() >= 3
    session.undo()
    assert session.coral_model().foundation.kind == "clamped" and tab.soil_form.rowCount() == 0
    # a station more, halfway along the selected piece
    tab.tower_table.setCurrentCell(0, 0)
    tab.add_station("tower")
    assert len(session.coral_model().tower) == 3
    # not a number: refused, the form as the file has it
    _type(tab._fields["damping"], "much")
    assert tab._fields["damping"].text() == "1"
    tab.remove()
    assert not (folder / "coral.txt").exists() and "no coral.txt" in tab.note.text()


def test_a_turbine_from_openfast_and_the_check(tab, tmp_path, monkeypatch):
    source = tmp_path / "turbine"
    source.mkdir()
    tab.import_turbine(str(openfast_files(source)))
    model = tab.session.coral_model()
    assert model.source == "OpenFAST: t.fst" and model.tp_mass == 50000
    assert model.water_depth == 40.0 and model.pile[0].z == -40.0  # the case's water
    assert tab.tower_table.horizontalHeaderItem(1).text() == "m (kg/m)"
    # the rotor: its parts, then operating in the wind, its files in the case
    assert tab.boxes["rotor"].isVisible() and tab.parts_holder.isVisible()
    assert not tab.lumped_holder.isVisible() and "Nacelle, hub, 3 blades" in tab.rna_note.text()
    tab.rotor_box.setCurrentIndex(tab.rotor_box.findData("operating"))
    _type(tab._fields["rotor.wind"], "12")
    text = tab.session.coral_text()
    assert "controller owt_ctl" in text and "wind steady U 12" in text
    assert (tmp_path / "flume" / "coral_files" / "af_01.dat").is_file()
    tab.session.undo()
    assert "wind steady" not in tab.session.coral_text()
    monkeypatch.setenv("LAGOON_CORAL", str(fake_coral(tmp_path)))
    tab.check()
    assert "CORAL" in tab.result.text() and "0.28 Hz (3.57 s) x" in tab.result.text()


def test_a_jacket_from_openfast_member_by_member(tab, tmp_path):
    source = tmp_path / "jacket"
    source.mkdir()
    tab.import_turbine(str(openfast_jacket_files(source)))
    model = tab.session.coral_model()
    assert model.kind == "jacket" and len(model.frame) == 32
    form = tab.kind_forms["jacket"]
    assert form.isVisible() and not tab.boxes["pile"].isVisible()
    shown = [box.title() for box, group in form._boxes if box.isVisible()]
    assert shown.count("Jacket") == 1
    assert not form.field("legs").isVisible() and "32 members as imported" in form.text_of_notes()
    # the case's water is 40 m, the jacket stands at -30 m (its files): said, kept
    assert "stands on z = -30 m" in tab.findings.text()
    fields = [w for i, w in form._widgets if getattr(i, "path", None) == "frame_n"]
    _type(fields[0], "4")
    assert tab.session.coral_model().frame_n == 4
    assert " n 4 section jkt_p" in tab.session.coral_text()
    tab.session.undo()
    assert tab.session.coral_model().frame_n == 2


def _choose(editor, keyword, name=""):
    """Choose a part in the parts editor's tree."""
    from PySide6.QtCore import Qt as _Qt

    tree = editor.tree
    for g in range(tree.topLevelItemCount()):
        group = tree.topLevelItem(g)
        for c in range(group.childCount()):
            node = group.child(c)
            index = node.data(0, _Qt.UserRole)
            item = editor.parts.items()[index]
            if item.keyword == keyword and (not name or item.name == name):
                tree.setCurrentItem(node)
                return index
    raise AssertionError(f"no {keyword} {name}")


def test_a_hand_written_coral_txt_is_edited_part_by_part(tab, tmp_path):
    path = tmp_path / "flume" / "coral.txt"
    path.write_text(
        "# mine\nrho 1025\nbody b mass 1 cog 0 0 0   # the float\n"
        "spring s a ground 0 0 -5 b b 0 0 0 k 100\ntime dt 0.01 end 10\n"
    )
    tab.refresh()
    editor, session = tab.parts_editor, tab.session
    assert "part by part (4 items)" in tab.note.text() and editor.isVisible()
    assert tab.check_button.isEnabled() and not tab.parts_button.isVisible()
    _choose(editor, "body", "b")
    assert editor._editors["mass"].text() == "1"
    assert session.data.highlight == (tab.case_id, "coral.txt", "part", 2)
    _type(editor._editors["mass"], "250")
    text = path.read_text()
    assert "body b mass 250 cog 0 0 0  # the float" in text and text.startswith("# mine\nrho 1025")
    assert editor.current == 2 and editor._editors["mass"].text() == "250"
    _type(editor._editors["name"], "float")  # a key of the spring that names the body
    assert "b b 0 0 0 k 100" in path.read_text() and editor._editors["name"].text() == "b"
    _type(editor._editors["name"], "buoy")
    assert "b buoy 0 0 0 k 100" in path.read_text()
    session.undo()
    assert "b b 0 0 0 k 100" in path.read_text()
    session.redo()
    editor.add("joint")
    assert "joint joint1 fixed ground buoy point 0 0 0" in path.read_text()
    assert editor.parts.items()[editor.current].keyword == "joint"
    box = editor._editors["@2"]
    box.setCurrentText("prismatic")
    assert "joint joint1 prismatic ground buoy" in path.read_text()
    _type(editor._editors["axis"], "0 0 1")
    assert "point 0 0 0 axis 0 0 1" in path.read_text()
    from lagoonviz.core.coral.run import find_coral

    if find_coral():  # CORAL reads it after each change and names the part it does not take
        assert "CORAL reads it" in editor.coral_label.text()
        _type(editor._editors["name"], "pivot")
        _type(editor._editors["point"], "0 0 x")
        assert "CORAL (joint pivot)" in editor.coral_label.text()
        _type(editor._editors["point"], "0 0 0")
        assert "CORAL reads it" in editor.coral_label.text()
    _choose(editor, "spring")
    _type(editor._editors["k"], "")  # a required option removed: said in the tree
    assert "k 100" not in path.read_text() and "'k' missing" in editor.problems.text()
    editor.remove()
    assert "spring" not in path.read_text()


def test_the_large_keywords_have_groups(tab, tmp_path):
    path = tmp_path / "flume" / "coral.txt"
    path.write_text(
        "time dt 0.01 end 10\nbody b mass 4000\n"
        "hydro h panel cylinder 2 1 12 6 3 bodies b frequencies 0.3 3 20 lid drift free\n"
    )
    tab.refresh()
    editor = tab.parts_editor
    _choose(editor, "hydro")
    panel = editor.findChild(QToolButton, "coralGroup_Panel solver (the database computed)")
    radiation = editor.findChild(QToolButton, "coralGroup_Radiation and switches")
    assert panel.isChecked() and "(3)" in panel.text() and not radiation.isChecked()
    assert editor._editors["panel"].text() == "cylinder 2 1 12 6 3"
    _type(editor._editors["frequencies"], "0.2 4 40")
    assert "frequencies 0.2 4 40 lid" in path.read_text()
    # the form is made anew after each change; a group opened stays open
    radiation = editor.findChild(QToolButton, "coralGroup_Radiation and switches")
    radiation.setChecked(True)
    editor._editors["state_space"].setChecked(True)
    assert path.read_text().rstrip().endswith("drift free state_space")
    assert editor.findChild(QToolButton, "coralGroup_Radiation and switches").isChecked()


def test_a_template_is_edited_as_parts_and_a_parts_model_is_new(tab, tmp_path):
    session = tab.session
    tab.new_model("wec")
    assert tab.parts_button.isVisible()
    tab.as_parts()
    model = session.coral_model()
    assert model.kind == "parts" and "lagoon-coral-builder" not in model.text()
    assert tab.parts_editor.isVisible() and "of LAGOON's CORAL builder" in model.text()
    session.undo()
    assert session.coral_model().kind == "wec"
    tab.new_model("parts")
    model = session.coral_model()
    assert model.kind == "parts" and model.uses_reef3d()
    assert "fluid_coupling origin 200 0.5 40" in model.text()  # the middle of the domain
    assert session.input_file("ctrl.txt", tab.case_id).int("Z 40") == 1


@pytest.mark.parametrize("kind", ["floating", "jacket", "wec", "boats"])
def test_the_other_kinds_have_their_forms(tab, kind):
    session = tab.session
    tab.new_model(kind)
    model = session.coral_model()
    assert model.kind == kind and "coral.txt of the builder" in tab.note.text()
    form = tab.kind_forms[kind]
    assert form.isVisible() and not tab.boxes["pile"].isVisible()
    assert "Masses" in tab.result.text() or "boats" in tab.result.text()
    if kind == "floating":
        _type(form.field("hull.mass"), "8000")
        assert session.coral_model().hull.mass == 8.0e6
        grid = form.table("moorings.lines").grid
        grid.item(0, 6).setText("950")
        assert session.coral_model().moorings.lines[0].L == 950.0
        assert session.coral_model().moorings.lines[0].az == -40.0  # the case's seabed
    elif kind == "jacket":
        _type(form.field("legs"), "3")
        assert session.coral_model().legs == 3
        grid = form.table("levels").grid
        grid.setCurrentCell(0, 0)
        form.table("levels").add_row()
        assert len(session.coral_model().levels) == 7
    elif kind == "wec":
        form.field("tuning").setCurrentIndex(form.field("tuning").findData("passive"))
        assert session.coral_model().tuning == "passive"
        assert form.field("tune_T").isEnabled() and not form.field("pto_c").isEnabled()
    else:
        grid = form.table("ropes").grid
        grid.item(2, 7).setCheckState(Qt.Checked)
        assert session.coral_model().ropes[2].floating
    for _ in range(2 if kind in ("floating", "jacket") else 1):  # each edit one step
        session.undo()
    assert session.coral_model() == model
    # the monopile's form again
    tab.new_turbine()
    assert not form.isVisible() and tab.boxes["pile"].isVisible()


def test_the_fatigue_of_a_jackets_joints_from_a_run(tab, tmp_path):
    import numpy as np

    tab.new_model("jacket")
    model = tab.session.coral_model()
    form = tab.kind_forms["jacket"]
    assert tab.fatigue_button.isVisible() and form.field("fatigue.sensors").isChecked()
    _type(form.field("fatigue.chord.AS"), "6")
    assert tab.session.coral_model().fatigue.chord.AS == 6.0
    # a run's output: one brace end swinging axially
    sensors = list(model.sensors())
    t = np.arange(0, 200.0, 0.05)
    columns = {"t": t}
    for s, *_ in sensors:
        for c in ("N", "My", "Mz"):
            columns[f"{s}_{c}"] = np.zeros_like(t)
    columns[f"{sensors[0][0]}_N"] = 1.0e6 * np.sin(0.6 * t)
    out = tmp_path / "flume" / "REEF3D_CORAL"
    out.mkdir()
    names = list(columns)
    np.savetxt(
        out / "jkt.dat", np.column_stack([columns[n] for n in names]), header=" ".join(names)
    )
    tab.fatigue()
    text = tab.result.text()
    assert "Fatigue" in text and f"{sensors[0][1][0]}.a chord" in text
    assert tab.session.coral_fatigue().worst(1)[0].side == "chord"
    tab.new_turbine()
    assert not tab.fatigue_button.isVisible()


def test_the_long_term_fatigue_of_a_turbine(tab, tmp_path):
    from lagoonviz.core.coral import longterm as lt

    session, folder = tab.session, tmp_path / "flume"
    tab.new_turbine()
    box = tab.longterm
    assert box.isVisible() and "No scatter diagram yet" in box.note.text()
    assert not box.run_button.isEnabled()
    table = tmp_path / "site.csv"
    table.write_text("Hs;Tp;dir;U;hours\n1.5;7;0;8;6000\n3.0;9;30;14;2760\n")
    box.import_table(str(table))
    scatter = session.coral_scatter()
    assert len(scatter.states) == 2 and scatter.total == pytest.approx(1.0)
    assert (folder / lt.SCATTER).is_file() and box.table.rowCount() == 2
    assert "2 sea states, 100 % of the time" in box.note.text() and box.run_button.isEnabled()
    box.table.item(0, 4).setText("50")  # a probability edited: said, Scale to 100 %
    assert session.coral_scatter().states[0].probability == pytest.approx(0.5)
    assert "Scale to 100 %" in box.note.text()
    box.normalize()
    assert session.coral_scatter().total == pytest.approx(1.0)
    # settled starts: 30 s of transient; unsettled 100 s, back to 30 s with it
    assert box.settle.isChecked() and session.coral_scatter().settings.transient == 30
    box.settle.setChecked(False)
    assert session.coral_scatter().settings.transient == 100
    session.undo()
    assert session.coral_scatter().settings.settle and box.settle.isChecked()
    _type(box.fields["duration"], "200")
    _type(box.fields["transient"], "20")
    _type(box.fields["dff"], "3")
    assert session.coral_scatter().settings.duration == 200
    session.undo()
    assert session.coral_scatter().settings.dff == 1.0
    session.redo()
    box.write_only()
    model = session.coral_model()
    cases = sorted((folder / lt.FOLDER).glob("ss*"))
    assert [c.name for c in cases] == ["ss001_seed1", "ss002_seed1"]
    assert "waves jonswap Hs 3 Tp 9" in (cases[1] / "coral.txt").read_text()
    # runs made elsewhere, read back
    import math

    import numpy as np

    time = np.arange(0, 220, 0.05)
    for k, case in enumerate(cases):
        M = (1 + k) * 1.0e7 * np.sin(2 * math.pi * 0.1 * time)
        cols = [time] + [np.zeros_like(time)] * 2 + [M] + [np.zeros_like(time)] * 2 + [0.1 * M]
        names = "t owt_mud_Fz owt_mud_Mx owt_mud_My owt_twr_Fz owt_twr_Mx owt_twr_My"
        np.savetxt(case / lt.output_name(model), np.column_stack(cols), header=names)
        (case / "done").touch()
    box.evaluate()
    text = box.results.text()
    assert "2 sea states counted, 100 % of the time; DFF 3" in text
    assert "monopile at the mudline point" in text and "years" in text


FLOAT = """\
time dt 0.01 end 1000
fluid_coupling origin 200 0.5 40
body box mass 500 cog 0 0 0
winch w a ground 0 0 9 b box 0 0 0 EA 200 hoist 0.1 from 1 until 5 compensate 0.8 tau 2
fluid_body box
"""


def test_a_finding_in_coral_txt_leads_to_its_part(window, tab, tmp_path):
    """The input check on a coupled case: its finding in coral.txt is a link to the
    part, and the CORAL page says how the parts fit ctrl.txt."""
    panel, folder = window.setup_panel, tmp_path / "flume"
    (folder / "coral.txt").write_text(FLOAT)
    ctrl = tab.session.input_file("ctrl.txt", tab.case_id)
    ctrl.set("Z 40", [1])
    panel.save()
    tab.refresh()
    assert "X 10 is off" in tab.findings.text()
    report = tab.session.check_input(tab.case_id)
    (finding,) = [f for f in report.problems if f.where.startswith("coral.txt:")]
    from lagoonviz.gui.panels.setup_editor import report_html

    assert finding.where == "coral.txt:5" and "line:coral.txt:5" in report_html(report, [])
    panel.tabs.setCurrentWidget(panel.editors["ctrl.txt"])
    panel.show_line("coral.txt", 5)
    editor = tab.parts_editor
    assert panel.guided.current_node() == "modules.coral"
    assert editor.parts.items()[editor.current].keyword == "fluid_body"


def test_words_at_several_places_are_not_moved(tab, tmp_path):
    folder = tmp_path / "flume"
    (folder / "coral.txt").write_text(FLOAT)
    tab.refresh()
    assert tab.select_line(4)
    editor, told = tab.parts_editor, []
    editor.refused.connect(told.append)
    more = editor._editors["more"]
    assert more.text() == "from 1 until 5 tau 2"
    _type(more, "from 1 until 6 tau 2")
    assert "hoist 0.1 from 1 until 6 compensate 0.8 tau 2" in (folder / "coral.txt").read_text()
    _type(editor._editors["more"], "from 1")
    assert told and "As text" in told[0]
    assert "until 6" in (folder / "coral.txt").read_text()
