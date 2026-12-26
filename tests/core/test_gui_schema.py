"""The Guided view's tree (lagoonviz.core.data.gui_schema): every command of both
catalogues has a place, the solver and the level choose what a node shows, a
command in a file is always shown, and a module that is off shows its switch."""

import json

import pytest

from lagoonviz.core.data.controlfile import CONTROL, CTRL, Catalog, ControlFile
from lagoonviz.core.data.gui_schema import LEVELS, UNSORTED, GuiSchema


def _files(ctrl: str = "", control: str = "") -> dict:
    return {CTRL: ControlFile(CTRL, ctrl), CONTROL: ControlFile(CONTROL, control)}


def test_every_command_of_both_catalogues_has_a_node():
    schema = GuiSchema.load()
    for file, name in ((CTRL, "reef3d"), (CONTROL, "divemesh")):
        for code in Catalog.load(name).commands:
            entry = schema.entry(file, code)
            assert entry is not None, (file, code)
            assert entry.node in schema.nodes
            assert entry.level in (*LEVELS, "Hidden")


def test_the_tree_is_ordered_and_whole():
    schema = GuiSchema.load()
    roots = [n.title for n in schema.roots()]
    assert roots[0] == "1 Model" and "11 Numerics (expert)" in roots
    walked = schema.walk()
    assert len(walked) == len(schema.nodes)
    for node in walked:
        assert not node.parent or node.parent in schema.nodes
    assert schema.title_path("waves.generation") == "7 Waves › Wave generation"
    assert schema.node_of(CTRL, "A 10") == "model.solver"
    assert schema.node_of(CONTROL, "B 10") == "grid.domain"


def test_the_solver_and_the_level_choose_what_a_node_shows():
    schema = GuiSchema.load()
    files = _files("A 10 5\nB 90 1\n")
    basic = [e.code for e in schema.shown("waves.generation", files, "NHFLOW", "Basic")]
    expert = [e.code for e in schema.shown("waves.generation", files, "NHFLOW", "Expert")]
    assert "B 92" in basic and "B 93" in basic
    assert set(basic) < set(expert)
    # T 10 is a CFD command: not for NHFLOW, there for CFD
    assert "T 10" not in [e.code for e in schema.shown("physics.turbulence", files, "NHFLOW")]
    assert "T 10" in [e.code for e in schema.shown("physics.turbulence", files, "CFD")]
    assert schema.count_shown("waves", files, "NHFLOW", "Expert") >= len(expert)


def test_a_command_in_a_file_is_always_shown():
    schema = GuiSchema.load()
    files = _files("A 10 5\nT 10 1\nD 10 4\n")
    turbulence = [e.code for e in schema.shown("physics.turbulence", files, "NHFLOW", "Basic")]
    assert "T 10" in turbulence  # CFD's, but in the file: shown (a check warns)
    numerics = [e.code for e in schema.shown("numerics.discretization", files, "NHFLOW", "Basic")]
    assert numerics == ["D 10"]
    assert [e.code for e in schema.given("physics.turbulence", files)] == ["T 10"]


def test_a_module_that_is_off_shows_its_switch_only():
    schema = GuiSchema.load()
    off = _files("A 10 5\n")
    assert not schema.switched_on("modules.floating.body", off)
    assert [e.code for e in schema.shown("modules.floating.body", off, "NHFLOW", "Expert")] == [
        "X 10"
    ]
    assert schema.shown("modules.floating.geometry", off, "NHFLOW", "Expert") == []
    on = _files("A 10 5\nX 10 1\n")
    assert schema.switched_on("modules.floating.geometry", on)
    assert len(schema.shown("modules.floating.geometry", on, "NHFLOW", "Standard")) > 3
    # a switch of DIVEMesh's file: geo.dat
    assert not schema.switched_on("bed.bathymetry", _files())
    assert schema.switched_on("bed.bathymetry", _files(control="G 10 1\n"))


def test_a_command_newer_than_the_schema_goes_to_unsorted(tmp_path):
    path = tmp_path / "schema.json"
    data = json.loads((GuiSchema.load.__globals__["_SCHEMA"]).read_text())
    del data["commands"]["ctrl.txt:P 51"]
    data["commands"]["ctrl.txt:B 92"]["node"] = "no.such.node"
    path.write_text(json.dumps(data))
    schema = GuiSchema.load(path)
    assert schema.node_of(CTRL, "P 51") == UNSORTED
    assert schema.node_of(CTRL, "B 92") == UNSORTED
    assert schema.entry(CTRL, "P 51").level == "Expert"


@pytest.mark.sources
def test_the_tool_drafts_a_workbook_and_builds_the_schema_from_it(tmp_path):
    import importlib.util
    from pathlib import Path

    tool = Path(__file__).resolve().parents[2] / "tools" / "gui_schema.py"
    spec = importlib.util.spec_from_file_location("gui_schema_tool", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = module.draft(None)
    assert len(rows) == len(Catalog.load("reef3d")) + len(Catalog.load("divemesh"))
    module.write_workbook(rows, tmp_path / "review.xlsx")
    again = module.read_workbook(tmp_path / "review.xlsx")
    assert module.schema(again) == module.schema(rows)
    # the tree of the tool is the tree LAGOON reads
    shipped = GuiSchema.load()
    assert [n for n, _, _ in module.TREE] == [n.id for n in shipped.walk()]
