# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Solids built from parts (lagoonviz.core.solid_builder): every shape with its volume, the
operations, one closed surface in the end, the case's files with it as one undo step, and
what the input check says of an STL."""

import math
import struct

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core import solid_builder as sb
from lagoonviz.core.data.divemesh import find_solids, read_stl
from lagoonviz.core.input_check import check_case

FOOT = {"x1": 4, "x2": 6, "y1": 3, "y2": 5, "z1": 0, "z2": 1}
COLUMN = {"x": 5, "y": 4, "z1": 0.5, "z2": 3, "r": 0.5}
#: a circle of 96 corners
CIRCLE = 48 * math.sin(2 * math.pi / 96)
DIKE = [[-1, 0], [1, 0], [0.5, 1], [-0.5, 1]]


@pytest.fixture
def case(tmp_path):
    folder = tmp_path / "pier"
    folder.mkdir()
    (folder / "control.txt").write_text("B 1 0.1\nB 10 0.0 10.0 0.0 8.0 0.0 4.0\nM 10 1\n")
    (folder / "ctrl.txt").write_text("A 10 5\nF 60 2.0\nN 41 10.0\nP 30 1.0\nM 10 1\n")
    return folder


@pytest.fixture
def session(case):
    session = Session()
    session.open_case(case)
    return session


def build(*parts, **options):
    return sb.Recipe(list(parts), **options).build()


def closed(corners):
    """Every edge between two triangles, once each way, and the volume positive."""
    points, index = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    t = index.reshape(-1, 3)
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    ways = {tuple(e) for e in edges.tolist()}
    return len(ways) == len(edges) and all((b, a) in ways for a, b in ways)


def volume(corners):
    p = corners - corners[0, 0]
    return np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6


def inside(corners, x, y, z):
    """As DIVEMesh and REEF3D tell it: a ray along x meets the surface an odd number of times."""
    a, b, c = (corners[:, k, 1:] - (y + 1e-7, z + 0.7e-7) for k in range(3))
    s = [p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] for p, q in ((b, c), (c, a), (a, b))]
    hit = ((s[0] > 0) & (s[1] > 0) & (s[2] > 0)) | ((s[0] < 0) & (s[1] < 0) & (s[2] < 0))
    w = np.array(s)[:, hit]
    at = (w * corners[hit, :, 0].T).sum(axis=0) / w.sum(axis=0)
    return int((at > x).sum()) % 2 == 1


@pytest.mark.parametrize(
    "shape, values, expected",
    [
        ("box", FOOT, 4),
        ("cylinder", COLUMN, 0.25 * CIRCLE * 2.5),
        ("cone", {"x": 0, "y": 0, "z1": 0, "z2": 3, "r1": 1, "r2": 0}, CIRCLE),
        ("cone", {"x": 0, "y": 0, "z1": 0, "z2": 3, "r1": 0, "r2": 1}, CIRCLE),
        ("cone", {"x": 0, "y": 0, "z1": 0, "z2": 3, "r1": 2, "r2": 1}, 7 * CIRCLE),
        (
            "pipe",
            {"x1": 0, "y1": 0, "z1": 0, "x2": 1, "y2": 2, "z2": -2, "r1": 0.1, "r2": 0.1},
            0.03 * CIRCLE,
        ),
        ("wedge_x", {**FOOT, "z1": 0, "z2": 3}, 6),
        ("wedge_x", {**FOOT, "z1": 3, "z2": 1}, 4),
        ("wedge_y", {**FOOT, "z1": 0, "z2": 3}, 6),
        ("wedge_y", {**FOOT, "z1": 3, "z2": 1}, 4),
        # a U, given clockwise
        (
            "outline",
            {
                "points": [(0, 3), (1, 3), (1, 1), (2, 1), (2, 3), (3, 3), (3, 0), (0, 0)],
                "z1": -1,
                "z2": 1,
            },
            14,
        ),
        ("profile", {"profile": DIKE, "line": [[0, 0], [0, 10]]}, 15),
        ("profile", {"profile": DIKE, "line": [[0, 0], [10, 0], [10, 10]]}, 30),
        # a ring: its line ends where it starts
        ("profile", {"profile": DIKE, "line": [[0, 0], [9, 0], [9, 9], [0, 9], [0, 0]]}, 54),
    ],
)
def test_every_shape_is_closed_and_has_its_volume(shape, values, expected):
    part = sb.Part(shape, values)
    built = build(part)
    assert closed(built.corners)
    assert built.volume == pytest.approx(expected, rel=1e-9)
    assert volume(built.corners) == pytest.approx(expected, rel=1e-9)
    assert built.bodies == 1
    turned = build(part.changed(turn=(10, 20, 30), move=(1, 2, 3)))
    assert closed(turned.corners) and turned.volume == pytest.approx(expected, rel=1e-9)
    assert sb.Part.from_dict(part.to_dict()) == part


def test_a_sphere():
    built = build(sb.Part("sphere", {"x": 1, "y": 2, "z": 3, "r": 2}))
    assert closed(built.corners)
    assert built.volume == pytest.approx(32 / 3 * math.pi, rel=5e-3)
    assert built.box == pytest.approx((-1, 0, 1, 3, 4, 5))


def test_a_profile_lies_right_of_its_line():
    profile = [[0, 0], [1, 0], [1, 1], [0, 1]]
    built = build(sb.Part("profile", {"profile": profile, "line": [[0, 0], [0, 5]]}))
    assert built.box == pytest.approx((0, 0, 0, 1, 5, 1))


def test_what_overlaps_is_counted_once():
    """The reason for all this: two shells in one STL leave water where they overlap."""
    foot, column = sb.Part("box", FOOT), sb.Part("cylinder", COLUMN)
    both = np.concatenate([build(foot).corners, build(column).corners])
    assert not inside(both, 5, 4, 0.75)  # in the footing and in the column
    built = build(foot, column)
    assert closed(built.corners) and built.bodies == 1
    assert all(inside(built.corners, 5, 4, z) for z in (0.25, 0.75, 2.0))
    assert built.volume == pytest.approx(4 + 0.25 * CIRCLE * 2)
    # an STL with the overlap: found, and joined when it is a part
    report = sb.examine(both)
    assert report.open == 0 and report.overlap == pytest.approx(0.125 * CIRCLE)
    assert report.overlap_at == pytest.approx((5, 4, 0.75))
    assert sb.joined(both).volume() == pytest.approx(built.volume)
    assert sb.examine(built.corners).overlap == 0


def test_subtract_intersect_and_the_order():
    foot = sb.Part("box", FOOT)
    hole = sb.Part("box", {**FOOT, "x1": 4.5, "x2": 5.5}, "subtract")
    assert build(foot, hole).volume == pytest.approx(2)
    assert build(foot, hole).bodies == 2
    assert build(foot, hole, sb.Part("box", FOOT)).volume == pytest.approx(4)  # filled again
    half = sb.Part("box", {**FOOT, "z2": 0.5}, "intersect")
    assert build(foot, half).volume == pytest.approx(2)


def test_copies_in_a_row_and_a_turn_about_the_middle():
    pile = sb.Part("box", {**FOOT, "y2": 4}, turn=(0, 0, 90), copies=3, step=(3, 0, 0))
    built = build(pile)
    assert built.bodies == 3 and built.volume == pytest.approx(6)
    assert built.box == pytest.approx((4.5, 2.5, 0, 11.5, 4.5, 1))


def test_map_coordinates_keep_their_digits():
    far = {"x1": 600000, "x2": 600002, "y1": 7.03e6, "y2": 7.03e6 + 1, "z1": 0, "z2": 1}
    column = {"x": 600001, "y": 7.03e6 + 0.5, "z1": 0.5, "z2": 3, "r": 0.4}
    built = build(sb.Part("box", far), sb.Part("cylinder", column))
    assert built.volume == pytest.approx(2 + 0.16 * CIRCLE * 2, rel=1e-6)
    lines = sb.stl_text(built.corners).split()
    numbers = [float(w) for n, w in enumerate(lines) if "vertex" in lines[max(n - 3, 0) : n]]
    assert closed(np.reshape(numbers, (-1, 3, 3)))


@pytest.mark.parametrize(
    "parts, index, words",
    [
        ([("box", {**FOOT, "x2": 4}, "add")], 0, "end must be larger"),
        ([("box", FOOT, "subtract")], 0, "first part is added"),
        ([("box", FOOT, "add"), ("box", FOOT, "subtract")], 1, "nothing of the solid is left"),
        ([("cylinder", {**COLUMN, "r": 0}, "add")], 0, "radius"),
        (
            [("outline", {"points": [(0, 0), (4, 4), (4, 0), (0, 3)], "z1": 0, "z2": 1}, "add")],
            0,
            "crosses itself",
        ),
        ([("outline", {"points": [(0, 0), (1, 1)], "z1": 0, "z2": 1}, "add")], 0, "three corners"),
        (
            [("profile", {"profile": DIKE, "line": [(0, 0), (0.5, 0), (0.5, 5)]}, "add")],
            0,
            "too tightly",
        ),
        (
            [("profile", {"profile": DIKE, "line": [(0, 0), (5, 0), (0, 0.1)]}, "add")],
            0,
            "turns back",
        ),
    ],
)
def test_what_makes_no_solid_is_said(parts, index, words):
    with pytest.raises(sb.BuildError, match=words) as error:
        build(*(sb.Part(s, v, o) for s, v, o in parts))
    assert error.value.part == index


def test_values_that_are_wrong_make_no_part():
    for shape, values, options in (
        ("cube", FOOT, {}),
        ("box", {"x1": 0}, {}),
        ("box", {**FOOT, "r": 1}, {}),
        ("box", {**FOOT, "x1": math.nan}, {}),
        ("box", FOOT, {"copies": 0}),
        ("box", FOOT, {"operation": "divide"}),
        ("box", FOOT, {"turn": (0, 0)}),
    ):
        with pytest.raises(ValueError):
            sb.Part(shape, values, **options)
    assert sb.parse_points("0 0, 1 0; 1 2\n0 2") == [(0, 0), (1, 0), (1, 2), (0, 2)]
    for text in ("", "0 0, 1", "a b", "0 inf"):
        with pytest.raises(ValueError):
            sb.parse_points(text)


def test_other_stls_open_hollow_and_thin():
    foot = build(sb.Part("box", FOOT)).corners
    room = {"x1": 4.5, "x2": 5.5, "y1": 3.5, "y2": 4.5, "z1": 0.2, "z2": 0.8}
    hollow = np.concatenate([foot, build(sb.Part("box", room)).corners])
    assert sb.examine(hollow).overlap == 0  # a shell within another: meant so
    assert sb.joined(hollow).volume() == pytest.approx(3.4)
    assert sb.joined(hollow[:, ::-1]).volume() == pytest.approx(3.4)  # inside out
    report = sb.examine(foot[1:])
    assert report.open == 3 and report.open_at is not None
    with pytest.raises(ValueError, match="not closed, 3 open edges"):
        sb.joined(foot[1:])
    plate = build(sb.Part("box", {**FOOT, "x2": 4.05})).corners
    assert sb.examine(plate, thin=0.2).thinnest == pytest.approx(0.05)
    assert sb.examine(plate, thin=0.02).thinnest is None
    assert sb.examine(plate, thin=0.05).thinnest is None  # as thick as that
    slab = build(sb.Part("box", {**FOOT, "y2": 3.05})).corners
    assert sb.examine(slab, thin=0.2).thinnest == pytest.approx(0.05)
    assert sb.examine(slab, thin=0.2, two_d=True).thinnest is None
    assert sb.examine(foot, thin=0.2).thinnest is None
    # a slope runs out to nothing: no wall
    wedge = build(sb.Part("wedge_x", {**FOOT, "z1": 0, "z2": 0.5})).corners
    assert sb.examine(wedge, thin=0.1).thin_share < 0.01


def test_a_solid_of_a_case_is_one_undo_step(session, case):
    assert session.solids() is None
    assert session.add_solid_part("box", FOOT, name="footing") == 0
    assert session.input_file("control.txt").value("S 1") == 1
    assert (case / "solid.stl").read_text().startswith("solid LAGOON")
    assert session.add_solid_part("cylinder", COLUMN) == 1
    session.change_solid_part(1, values={"r": 0.4}, copies=2, step=(0, 1, 0))
    drain = {"x1": 3, "y1": 4, "z1": 0.4, "x2": 7, "y2": 4, "z2": 0.4, "r1": 0.2, "r2": 0.2}
    session.add_solid_part("pipe", drain, "subtract")
    session.move_solid_part(2, 1)
    parts = session.solids().recipes["solid.stl"].parts
    assert [p.shape for p in parts] == ["box", "pipe", "cylinder"]
    built = sb.built(session.solids().recipes["solid.stl"], case)
    written = read_stl(case / "solid.stl")
    assert closed(written) and volume(written) == pytest.approx(built.volume)
    text = (case / "solid.stl").read_text()

    # a change that makes no solid writes nothing
    with pytest.raises(ValueError):
        session.change_solid_part(0, values={"x2": 1})
    assert (case / "solid.stl").read_text() == text

    # the script makes the same solid again
    script = session.to_script()
    for _ in range(5):
        session.undo()
    assert sorted(p.name for p in case.iterdir()) == ["control.txt", "ctrl.txt"]
    assert "S 1" not in session.input_file("control.txt")
    exec(script, {})
    assert (case / "solid.stl").read_text() == text

    # the last part goes, the solid with it
    other = Session()
    other.open_case(case)
    for index in (2, 1, 0):
        other.remove_solid_part(index)
    assert other.solids() is None and not (case / "solid.stl").exists()


def test_what_reads_the_solid(session, case):
    session.set_input("control.txt", "S 7", [1.0, 0.0, 0.0])
    session.add_solid_part("box", FOOT)
    assert "S 7" not in session.input_file("control.txt")  # it is in its place
    done = session.set_solid_reader("B 230")
    ctrl = session.input_file("ctrl.txt")
    assert ctrl.value("B 230") == 1 and "S 1" not in session.input_file("control.txt")
    assert ctrl.values("B 201") == [0.4, 0.05, 500.0, 2.0]
    assert any("B 230 1" in text for text in done)
    session.undo()
    assert session.input_file("control.txt").value("S 1") == 1 and "B 230" not in ctrl

    session.add_solid_part("box", FOOT, file="floating.stl")
    assert session.input_file("ctrl.txt").value("X 180") == 1
    assert (case / "floating.stl").is_file()
    with pytest.raises(ValueError):
        session.add_solid_part("box", FOOT, file="ship.stl")


def _elsewhere(case, name="solid.stl"):
    """A binary STL of two boxes that overlap, made by another program."""
    corners = np.concatenate(
        [build(sb.Part("box", {**FOOT, "z1": z, "z2": z + 1})).corners for z in (0, 0.5)]
    )
    data = b"another program".ljust(80) + struct.pack("<I", len(corners))
    for triangle in corners:
        data += struct.pack("<12fH", 0, 0, 0, *triangle.ravel(), 0)
    (case / name).write_bytes(data)
    return data


def test_an_stl_made_elsewhere_is_not_written_over(session, case):
    data = _elsewhere(case)
    with pytest.raises(ValueError, match="not built here"):
        session.add_solid_part("box", FOOT)
    assert (case / "solid.stl").read_bytes() == data and not (case / "solids.json").exists()

    session.set_input("control.txt", "S 1", [1])
    session.set_input("control.txt", "S 4", [2.0])
    session.set_input("control.txt", "S 7", [1.0, 0.0, 0.0])
    session.start_solid_from_file()
    recipe = session.solids().recipes["solid.stl"]
    built = sb.built(recipe, case)
    assert built.volume == pytest.approx(6 * 8) and built.box[0] == pytest.approx(9)
    assert "S 4" not in session.input_file("control.txt")
    session.add_solid_part("box", {**FOOT, "x1": 13, "x2": 14, "y1": 6, "y2": 10})
    session.undo()
    session.undo()
    assert (case / "solid.stl").read_bytes() == data  # as it was, binary
    assert sorted(p.name for p in case.iterdir()) == ["control.txt", "ctrl.txt", "solid.stl"]


def test_an_stl_as_a_part(session, case, tmp_path):
    source = tmp_path / "from CAD.stl"
    _elsewhere(tmp_path, source.name)
    index = session.import_solid_part(source)
    part = session.solids().recipes["solid.stl"].parts[index]
    assert part.values["file"] == "from_CAD.stl" and (case / "from_CAD.stl").is_file()
    assert sb.built(session.solids().recipes["solid.stl"], case).volume == pytest.approx(6)
    session.undo()
    assert not (case / "from_CAD.stl").exists()

    corners = read_stl(source)[1:]
    source.write_text(sb.stl_text(corners))
    with pytest.raises(ValueError, match="not closed"):
        session.import_solid_part(source)
    assert sorted(p.name for p in case.iterdir()) == ["control.txt", "ctrl.txt"]


def test_the_hulls_place_is_one_for_all(session, case):
    _elsewhere(case, "floating.stl")
    session.set_input("ctrl.txt", "X 182", [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="X 182"):
        session.add_solid_part("box", FOOT, file="floating-1.stl")
    assert not (case / "solids.json").exists() and not (case / "floating-1.stl").exists()


def test_it_is_drawn_and_a_part_lights_up(session, case):
    session.add_solid_part("box", FOOT)
    session.add_solid_part("cylinder", COLUMN)
    setup = session.data.case_setup(session._case_id(None))
    marks = [m for m in setup.marks() if m.file == sb.FILE]
    assert [(m.occurrence, m.quiet) for m in marks] == [(-1, False), (0, True), (1, True)]
    assert len(marks[0].body) and len(marks[1].segments) == 12


def test_a_solid_written_since_divemesh_ran_is_shown(session, case):
    import os

    session.add_solid_part("box", FOOT)
    session.save_inputs()
    vtp = case / "DIVEMesh_Paraview" / "REEF3D_Solid.vtp"
    vtp.parent.mkdir()
    vtp.write_text("")
    now = (case / "solid.stl").stat().st_mtime
    os.utime(vtp, (now + 60, now + 60))
    assert find_solids(case) == vtp
    os.utime(case / "solid.stl", (now + 120, now + 120))
    assert find_solids(case) == case / "control.txt"


def test_the_input_check_looks_at_the_surface(case):
    foot, column = (build(p).corners for p in (sb.Part("box", FOOT), sb.Part("cylinder", COLUMN)))
    plate = build(sb.Part("box", {"x1": 1, "x2": 1.05, "y1": 0, "y2": 8, "z1": 0, "z2": 3}))
    with open(case / "control.txt", "a") as file:
        file.write("S 1 1\n")

    def said():
        return [p.message for p in check_case(case).problems if p.where == "solid.stl"]

    assert any("S 1 1 reads it" in text for text in said())
    path = case / "solid.stl"
    path.write_text(sb.stl_text(np.concatenate([foot, column])))
    assert len(said()) == 1 and "overlap" in said()[0] and "at (5, 4, 0.75)" in said()[0]
    path.write_text(sb.stl_text(foot[1:]))
    assert len(said()) == 1 and "not closed: 3 open edges" in said()[0]
    path.write_text(sb.stl_text(plate.corners))
    assert len(said()) == 1 and "0.05 m thick" in said()[0]
    path.write_text(sb.stl_text(build(sb.Part("box", FOOT), sb.Part("cylinder", COLUMN)).corners))
    assert said() == []


def test_a_file_that_cannot_be_read_says_so(session, case):
    (case / "solids.json").write_text('{"solids": {"ship.stl": {"parts": []}}}')
    with pytest.raises(ValueError, match="solids.json"):
        session.solids()
    (case / "solids.json").write_text("{")
    with pytest.raises(ValueError, match="solids.json"):
        session.solids()


def test_a_new_part_beside_the_others():
    domain = (0.0, 10.0, 0.0, 4.0, 0.0, 2.0)
    box = sb.default_part("box", domain)
    first = sb.Recipe([box]).build().parts
    pile, free = sb.beside(sb.default_part("cylinder", domain), first, domain)
    assert free and pile.values["x"] - pile.values["r"] >= box.values["x2"]
    line, free = sb.beside(sb.default_part("profile", domain), first, domain)
    assert free and line.values["line"][0][0] == line.values["line"][1][0] > box.values["x2"]
    # no room after it: before it; nowhere: left where it is
    late = sb.Part("box", {**box.values, "x1": 5.0, "x2": 9.8})
    pile, free = sb.beside(pile, sb.Recipe([late]).build().parts, domain)
    assert free and pile.values["x"] + pile.values["r"] <= 5.0
    wall = sb.Part("box", {**box.values, "x1": 0.1, "x2": 9.9})
    assert sb.beside(box, sb.Recipe([wall]).build().parts, domain) == (box, False)
