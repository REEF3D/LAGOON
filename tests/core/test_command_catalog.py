"""The catalogue tool: commands the guides do not describe yet take their title, text
and default from the comment of their default in the program's ini.cpp."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _tool():
    spec = importlib.util.spec_from_file_location(
        "command_catalog", ROOT / "tools/command_catalog.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_undocumented_commands_from_the_defaults(tmp_path):
    tool = _tool()
    ini = tmp_path / "ini.cpp"
    ini.write_text(
        "    Q68=1;  // int bedload layer: bed shear stress, 0 log law, 1 max(log law, 0.3 rho k)\n"
        "    Q76=-1.0e20;        // double fixed (non-erodible) parcel bed upstream of x = Q76\n"
        "    A225=1;    // int SFLOW Riemann solver: 1 HLL, 2 HLLC\n"
        "    A10=6;\n"
    )  # fmt: skip
    defaults = tool.read_defaults(ini)
    assert defaults["Q 76"] == (
        "double",
        "fixed (non-erodible) parcel bed upstream of x = Q76",
        "-1.0e20",
    )
    blank = {"title": "", "repeat": False, "params": [], "values": 1, "options": {},
             "default": [], "text": "Not in the user guide yet.", "documented": False}  # fmt: skip
    commands = {
        "Q 68": dict(blank),
        "Q 76": dict(blank),
        "A 225": dict(blank),
        "A 10": {"title": "Model", "values": 1, "params": [], "default": ["6"], "text": "Guide."},
    }
    tool.describe_from_defaults(commands, defaults)
    assert commands["Q 68"]["title"] == "Bedload layer: bed shear stress"
    assert commands["Q 68"]["text"].endswith("0.3 rho k). Not in the user guide yet.")
    assert commands["Q 68"]["params"] == [{"name": "", "type": "int"}]
    assert commands["Q 68"]["default"] == ["1"]
    assert commands["Q 76"]["default"] == ["-1.0e20"]
    assert commands["A 225"]["title"] == "SFLOW Riemann solver"
    assert commands["A 10"]["title"] == "Model"  # described by the guide: kept


@pytest.mark.sources
def test_the_bedload_layer_commands_are_in_the_catalogue():
    commands = json.loads(
        (ROOT / "src/lagoonviz/core/data/catalog/reef3d.json").read_text(encoding="utf-8")
    )["commands"]
    for code in ("Q 68", "Q 69", "Q 70", "Q 72", "Q 74", "Q 75", "Q 76", "Q 77", "Q 78", "Q 79"):
        assert commands[code]["title"] and commands[code]["values"] == 1, code


@pytest.mark.sources
def test_the_ice_commands_are_in_the_catalogue():
    """FNPF ice: air-ice drag, overwash and its weir coefficient, the lid pressure cap,
    the edge form drag (hans_dev, not in the guide yet)."""
    commands = json.loads(
        (ROOT / "src/lagoonviz/core/data/catalog/reef3d.json").read_text(encoding="utf-8")
    )["commands"]
    for code in ("A 413", "A 414", "A 415", "A 416", "A 417"):
        assert commands[code]["title"].startswith("Ice") and commands[code]["values"] == 1, code
    assert commands["A 414"]["default"] == ["0"] and commands["A 416"]["default"] == ["1.0"]
    # the floes of all solvers, not of FNPF alone
    assert commands["A 380"]["modules"] == commands["A 381"]["modules"] == "SFNC"


def test_titles_and_value_names_from_the_heads():
    """The head of a command names its values and gives its title; a title may start
    with a short word or a symbol (``Ice floes``, ``$t/T$ before ...``), and values
    named in words have no title (``wave height, wave period``)."""
    blue = r"{\color{blue} {%s}}"
    d, i = blue % "double", blue % "int"
    heads = {
        "B 93": f"{d} wave height, {d} wave period",
        "B 71": f"{d} value, {d} distance, {d} line angle",
        "A 380": f"{i} Ice floes",
        "A 317": f"{i} Bed metrics",
        "S 47": f"{d} $t/T$ before sediment transport starts",
        "B 264": f"{d} KC number for the VRANS porous media resistance",
        "B 230": f"{i} VRANS, read STL file and generate porous solid",
        "P 51": f"{d} $x$, {d} $y$ Wave gauge",
        "B 411": f"{i} ID, {d} Q patchBC discharge",
        "X 502": f"{d} $B$ \\quad PTO linear damper",
        "G 1": f"{i} Mesh refinement: number of refined levels",
        "N 41": f"{d} Maximum simulated time",
        "D 11": f"{d} $\\Delta$x, $\\Delta$y, $\\Delta$z",
    }
    body = "\n".join(f"\\item[{code}] {head} \\\\\n Text.\n" for code, head in heads.items())
    commands = _tool().parse(f"START\n{body}\nEND", "START", "END")["commands"]

    def got(code):
        entry = commands[code]
        return entry["title"], [p["name"] for p in entry["params"]]

    assert got("B 93") == ("wave height, wave period", ["wave height", "wave period"])
    assert got("B 71") == ("value, distance, line angle", ["value", "distance", "line angle"])
    assert got("A 380") == ("Ice floes", [""])
    assert got("A 317") == ("Bed metrics", [""])
    assert got("S 47") == ("t/T before sediment transport starts", [""])
    assert got("B 264") == ("KC number for the VRANS porous media resistance", [""])
    assert got("B 230") == ("VRANS, read STL file and generate porous solid", [""])
    assert got("P 51") == ("Wave gauge", ["x", "y"])
    assert got("B 411") == ("patchBC discharge", ["ID", "Q"])
    assert got("X 502") == ("PTO linear damper", ["B"])
    assert got("G 1") == ("Mesh refinement: number of refined levels", [""])
    assert got("N 41") == ("Maximum simulated time", [""])
    assert got("D 11") == ("Δx, Δy, Δz", ["Δx", "Δy", "Δz"])


def test_the_last_command_of_a_pass_reads_only_its_own_values(tmp_path):
    """What the reader does after its first pass (it reads on with ``control>>c``) is
    not a value of the last command there: Z 40, later Z 50 were taken to need two."""
    reader = tmp_path / "read_control.cpp"
    reader.write_text(
        "while(!control.eof()) { control>>c; switch(c) {\n"
        "case 'P': control>>numint; switch(numint) {\n"
        "case 51: ++P51; clear(c,numint); break; } break;\n"
        "case 'Z': control>>numint; switch(numint) {\n"
        "case 40: control>>Z40; clear(c,numint); break; } break; } }\n"
        "control.close(); control.clear();\n"
        "while(!control.eof()) { control>>c; switch(c) {\n"
        "case 'P': control>>numint; switch(numint) {\n"
        "case 51: control>>P51_x[n]>>P51_y[n]; clear(c,numint); break; } break; } }\n"
        "control.close();\n"
        "void other() { control>>a>>b>>d; }\n"
    )
    assert _tool().read_source(reader) == {
        "P 51": {"values": 2, "repeat": True},
        "Z 40": {"values": 1, "repeat": False},
    }


def test_old_commands_are_told_not_offered(tmp_path):
    """From REEF3D's reader: what it leaves out, what it stops at, what is there instead."""
    from lagoonviz.core.data.controlfile import ControlFile, catalog_for

    source = tmp_path / "read_control.cpp"
    source.write_text(
        "case 'A': control>>numint;\n switch(numint)\n"
        " case 315: retired_key(control,p,c,numint);\n"
        ' case 500: cout<<endl<<"!!! A 500 is no longer a key: N 60 switches it !!!"<<endl;\n'
        " case 534: control>>A534;\n case 510: control>>A510;\n"
    )
    found = _tool().read_retired(source)
    assert found["A 315"] == {} and found["A 500"] == {"stops": True, "text": "N 60 switches it"}
    assert found["A 534"]["stops_at"] == 1 and "A 510" not in found
    catalog = catalog_for("ctrl.txt")
    assert not set(catalog.retired) & set(catalog.commands)
    path = tmp_path / "ctrl.txt"
    problems = catalog.check(ControlFile(path, "A 10 5\nA 500 1\nA 534 1\nA 534 0\nA 315 1\n"))
    assert [(p.code, p.level) for p in problems] == [
        ("A 500", "error"), ("A 534", "error"), ("A 534", "warning"), ("A 315", "warning"),
    ]  # fmt: skip
    assert "N 60" in problems[0].message and "A 510 11" in problems[1].message


def test_the_programs_own_defaults_count(tmp_path):
    tool = _tool()
    ini = tmp_path / "ini.cpp"
    ini.write_text(
        "    A518=1;  // int bed\n    N40=-1;  // int scheme, chosen by the case\n"
        "    X21=1;   // int density given\n    X21_d=900.0;  // double density\n"
    )
    entry = {"values": 1, "options": {}, "text": "", "title": "t"}
    commands = {
        "A 518": entry | {"default": ["2"]},
        "N 40": entry | {"default": ["3"]},
        "X 21": entry | {"default": ["900.0"]},
    }
    assert tool.program_defaults(commands, tool.read_defaults(ini)) == ["A 518: 2 -> 1"]
    assert commands["A 518"]["default"] == ["1"]
    assert commands["N 40"]["default"] == ["3"] and "chosen" in commands["N 40"]["default_text"]
    assert commands["X 21"]["default"] == ["900.0"]


def test_the_third_fluid_is_retired(tmp_path):
    from lagoonviz.core.data.controlfile import ControlFile, catalog_for

    catalog = catalog_for("ctrl.txt")
    for code in _tool().THIRD_FLUID:
        assert code not in catalog and code in catalog.retired, code
    text = "A 10 6\nF 30 3\nF 300 3\nF 370 0.0 1.0 0.0 1.0 0.0 0.3\n"
    problems = catalog.check(ControlFile(tmp_path / "ctrl.txt", text))
    assert [(p.code, p.level) for p in problems] == [("F 300", "warning"), ("F 370", "warning")]
