# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Any coral.txt part by part: read and written back as it was, options changed in
place as CORAL finds them, references checked and renamed, templates as parts,
the standalone check's file, the drawing per part."""

import pytest

from lagoonviz.core.coral import KINDS, read
from lagoonviz.core.coral.drawing import draw_parts
from lagoonviz.core.coral.keywords import KEYWORDS
from lagoonviz.core.coral.parts import Parts
from lagoonviz.core.coral.run import check_model, find_coral
from lagoonviz.core.coral.statements import parse, references, write

HAND = """\
# a hand-written file
time dt 0.01 end 60   # one minute

body hull mass 2e6 inertia 1e9 1e9 2e9 cog 0 0 -5 \\
     rpy 0 0 0
section steel tube D 6 t 0.06 E 2.1e11 G 8.08e10 rho 7850
member tower p1 0 0 0 p2 0 0 80 n 8 section steel end1 hull
body nacelle mass 3e5 cog 0 0 82
joint top fixed tower:8 nacelle point 0 0 80
line_type chain d 0.1 mass 60 EA 6e8
point clump 100 0 -40 mass 5000
mooring d dynamic a ground 300 0 -60 b clump type chain L 210 nseg 10
mooring m2 dynamic a clump b hull 10 0 -10 type chain L 95
spring s1 a ground 0 0 -60 b hull 0 0 -10 k 1e5
waves regular H 2 T 8
fluid_kinematics
wigglewaggle 1 2 3
"""


def _at(parts, keyword, name):
    return next(
        i for i, it in enumerate(parts.items()) if it.keyword == keyword and it.name == name
    )


def test_a_file_comes_back_as_it_was():
    items = parse(HAND)
    assert write(items) == HAND
    hull = next(i for i in items if i.name == "hull")
    assert hull.words[-4:] == ["rpy", "0", "0", "0"] and len(hull.raw) == 2
    assert items[1].comment == "one minute"
    assert [i.keyword for i in items[:3]] == ["", "time", ""]


def test_options_are_found_as_coral_finds_them():
    items = parse(HAND)
    moor = next(i for i in items if i.keyword == "mooring" and i.name == "d")
    # the line named "d" is no diameter: keys are searched from the third word
    assert moor.option("d") is None and moor.option("L") == ["210"]
    assert moor.option("a") == ["ground", "300", "0", "-60"] and moor.option("b") == ["clump"]
    body = next(i for i in items if i.name == "hull")
    assert body.option("inertia") == ["1e9", "1e9", "2e9"]
    assert body.option("cog") == ["0", "0", "-5"]
    changed = body.with_option("mass", ["2.5e6"])
    assert changed.words[:4] == ["body", "hull", "mass", "2.5e6"] and changed.raw is None
    assert changed.with_option("offset", ["0", "0", "1"]).words[-4:] == ["offset", "0", "0", "1"]
    assert changed.with_option("rpy", None).option("rpy") is None
    unknown = items[-1]
    assert unknown.spec is None and unknown.more() == []  # changed as text only
    pose = parse("hydro h file a.db bodies b1 b2 memory 60 0.05 state_space\n")[0]
    assert pose.option("bodies") == ["b1", "b2"] and pose.option("memory") == ["60", "0.05"]
    assert parse("hydro h mystery 3 file a.db bodies b\n")[0].more() == ["mystery", "3"]


def test_the_parts_objects_references_and_checks():
    parts = Parts.from_text(HAND)
    objects = parts.objects()
    assert set(objects["body"]) == {"hull", "nacelle"} and "tower" in objects["member"]
    assert parts.known("body", "tower:8", objects) and not parts.known("body", "tower:x", objects)
    found = {(f.level, f.message) for f in parts.check()}
    assert ("note", "'wigglewaggle' is not in the editor's catalog: kept as it is") in found
    assert not [f for f in parts.check() if f.level == "error"]
    broken = parts.with_option(_at(parts, "member", "tower"), "section", ["copper"])
    assert any("no section 'copper'" in f.message for f in broken.check())
    missing = parts.with_option(_at(parts, "body", "hull"), "mass", None)
    assert any("'mass' missing" in f.message for f in missing.check())
    refs = references(parts.items()[_at(parts, "joint", "top")])
    assert [(r.kind, r.name) for r in refs] == [("body", "tower:8"), ("body", "nacelle")]


def test_renaming_follows_every_reference():
    parts = Parts.from_text(HAND)
    renamed = parts.renamed(_at(parts, "member", "tower"), "column")  # its nodes too
    text = renamed.text()
    assert "member column p1" in text and "fixed column:8 nacelle" in text
    hull = parts.renamed(_at(parts, "body", "hull"), "platform")
    text = hull.text()
    assert "end1 platform" in text and "b platform 10 0 -10" in text
    assert "b platform 0 0 -10" in text and "body platform mass" in text
    with pytest.raises(ValueError):
        parts.renamed(_at(parts, "body", "hull"), "nacelle")
    with pytest.raises(ValueError, match="key of spring"):  # 'b float ...' is the float flag
        parts.renamed(_at(parts, "body", "hull"), "float")
    clash = Parts.from_text(HAND.replace("hull", "float"))
    assert any("one of its keys" in f.message for f in clash.check())
    # the lines not touched stay as they were
    assert hull.lines[1] == "time dt 0.01 end 60   # one minute"


def test_adding_duplicating_moving_and_variants():
    parts = Parts.from_text(HAND)
    added, at = parts.added("spring")
    item = added.items()[at]
    assert item.keyword == "spring" and item.name == "load1" and item.option("b")[0] == "hull"
    copy, at = parts.duplicated(_at(parts, "body", "hull"))
    assert copy.items()[at].name == "hull1"
    moved, at = parts.moved(1, 1)  # past the blank line and the comment
    assert moved.items()[at].keyword == "time" and moved.items()[at - 1].keyword == "body"
    waves = next(i for i, it in enumerate(parts.items()) if it.keyword == "waves")
    js = parts.with_variant(waves, "jonswap").items()[waves]
    assert js.words[:2] == ["waves", "jonswap"] and js.option("H") is None
    for kw in KEYWORDS.values():  # every template reads back without errors of its own
        made, at = Parts.example().added(kw.name)
        item = made.items()[at]
        assert item.keyword == kw.name and item.spec is kw


def test_templates_become_parts_without_problems():
    for kind, cls in KINDS.items():
        parts = Parts.from_model(cls.example())
        assert not [f for f in parts.check() if f.level != "note"], kind
        assert "lagoon-coral-builder" not in parts.text()
        assert read(parts.text()).kind == "parts"


def test_the_standalone_file_of_the_check(tmp_path):
    parts = Parts.from_text(HAND + "modes 3\nhydro h file hull.db bodies hull excitation fluid\n")
    text = parts.text(standalone=True, extra=["static", "modes 6"], files=str(tmp_path))
    assert "fluid_kinematics" not in text and "waves" not in text
    assert "modes 6" in text and "modes 3" not in text and "excitation" not in text
    assert f"file {tmp_path}/hull.db" in text
    assert parts.files() == ["hull.db"] and parts.uses_reef3d()
    moved = parts.relocate({"hull.db": "coral_files/hull.db"})
    assert "file coral_files/hull.db" in moved.text()
    rotor = parse("rotor r hub 0 0 90 axis 1 0 0 R_hub 2 blade b.dat airfoils 2 a.dat c.dat\n")
    assert Parts(write(rotor).splitlines()).files() == ["b.dat", "a.dat", "c.dat"]


def test_the_placement_and_the_run():
    parts = Parts.example()
    assert parts.swl == 0.0 and parts.end == 100.0 and parts.output_dt == 0.05
    parts.x, parts.y, parts.swl = 200.0, 15.0, 40.0
    parts.end = 300.0
    assert "fluid_coupling origin 200 15 40" in parts.text() and "end 300" in parts.text()
    alone = Parts.from_text("time dt 0.01 end 5\nbody b mass 1\n")
    alone.x = 5.0  # not coupled: nowhere in the fluid
    assert alone.swl is None and "fluid_coupling" not in alone.text()


def test_drawn_part_by_part():
    text = HAND + "fluid_coupling origin 0 0 40\n"
    by_item, label = draw_parts(text, water_level=40.0)
    items = parse(text)
    kinds = {items[i].keyword for i in by_item}
    assert {"body", "member", "joint", "point", "mooring", "spring"} <= kinds
    moor = next(i for i, it in enumerate(items) if it.keyword == "mooring" and it.name == "d")
    a, b = by_item[moor][0]
    assert list(a) == [300, 0, -20] and list(b) == [100, 0, 0]  # to the clump, 40 m up
    assert label[2] > 80


@pytest.mark.skipif(not find_coral(), reason="no CORAL program")
def test_coral_checks_the_example():
    check = check_model(Parts.example())
    assert check.ok, check.error or check.log[-500:]
    assert 0.01 < check.modes[0].frequency < 1


@pytest.mark.skipif(not find_coral(), reason="no CORAL program")
def test_coral_reads_the_parts_and_names_the_item():
    from lagoonviz.core.coral.run import read_parts

    parts = Parts.example()
    read = read_parts(parts)
    assert read.ok and "1 bodies" in read.summary
    i = _at(parts, "mooring", "m2")
    read = read_parts(parts.with_option(i, "type", ["rope"]))
    assert not read.ok and read.item == i and "line type 'rope'" in read.message
    # a hand-written file: comments, a continuation and a blank line before it
    j = _at(Parts.from_text(HAND), "joint", "top")
    bad = Parts.from_text(HAND.replace("joint top fixed tower:8", "joint top fixed tower:80"))
    read = read_parts(bad.with_words(len(bad.items()) - 1, []))  # the unknown keyword gone
    assert not read.ok and read.item == j, read


def _stl(path, triangles, binary=True):
    import struct

    if binary:
        data = bytearray(80) + struct.pack("<I", len(triangles))
        for t in triangles:
            data += struct.pack("<3f", 0, 0, 0) + b"".join(struct.pack("<3f", *v) for v in t)
            data += b"\0\0"
        path.write_bytes(bytes(data))
    else:
        lines = ["solid t"]
        for t in triangles:
            lines += ["facet normal 0 0 0", "outer loop"]
            lines += [f"vertex {v[0]} {v[1]} {v[2]}" for v in t]
            lines += ["endloop", "endfacet"]
        path.write_text("\n".join(lines + ["endsolid t"]) + "\n")


TETRA = [
    ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
    ((0, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((0, 0, 0), (0, 0, 1), (1, 0, 0)),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
]


def test_meshes_are_read_placed_and_drawn(tmp_path):
    from lagoonviz.core.coral.meshes import mesh_edges

    _stl(tmp_path / "b.stl", TETRA)
    _stl(tmp_path / "a.stl", TETRA, binary=False)
    for name in ("a.stl", "b.stl"):
        edges = mesh_edges(name, tmp_path, scale=2.0, rotz=90.0, at=(10, 0, 0))
        assert edges.shape == (6, 2, 3)  # the tetrahedron's six edges, each once
        xs, ys = edges[:, :, 0], edges[:, :, 1]
        assert xs.min() == pytest.approx(8.0) and ys.max() == pytest.approx(2.0)
    # WAMIT: one panel mirrored about x = 0 and y = 0
    (tmp_path / "q.gdf").write_text(
        "a quarter\n2.0 9.81\n1 1\n1\n0 0 0  1 0 0  1 1 0  0 1 0\n".replace("  ", "\n")
    )
    edges = mesh_edges("q.gdf", tmp_path)
    assert edges[:, :, 0].min() == pytest.approx(-2.0)
    assert edges[:, :, 1].max() == pytest.approx(2.0)
    (tmp_path / "n.dat").write_text(
        "2 0\n1 0 0 -1\n2 1 0 -1\n3 1 1 -1\n4 0 1 -1\n0 0 0 0\n1 2 3 4\n0 0 0 0\n"
    )
    assert mesh_edges("n.dat", tmp_path).shape == (4, 2, 3)
    assert mesh_edges("none.stl", tmp_path).shape == (0, 2, 3)
    for shape, numbers in (("sphere", [2]), ("cylinder", [2, 5]), ("box", [4, 2, 1]),
                           ("wigley", [10, 1, 0.5])):  # fmt: skip
        edges = mesh_edges(shape, None, numbers)
        assert len(edges) and edges[:, :, 2].max() <= 1e-9  # below the still water
    text = (
        "body b mass 1\nshape b stl b.stl at 10 0 0\n"
        "hydro h panel cylinder 2 5 12 6 3 at 50 0 0 bodies b frequencies 1 2 2\n"
        "fk f body b mesh a.stl scale 3\n"
    )
    by_item, _ = draw_parts(text, water_level=20.0, folder=tmp_path)
    assert set(by_item) == {0, 1, 2, 3}
    assert by_item[2][:, :, 0].min() == pytest.approx(48.0)
    assert by_item[2][:, :, 2].min() == pytest.approx(15.0)  # 5 m draft below the water at 20
    assert by_item[3][:, :, 0].max() == pytest.approx(3.0)
