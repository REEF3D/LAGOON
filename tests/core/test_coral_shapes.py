# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""CORAL's bodies drawn in the colours of their STL's parts, and not twice."""

import numpy as np
import pytest
from coral_landing import FACES, box, landing, store_bodies, write_stl

from lagoonviz.core import Session
from lagoonviz.core.coral.shapes import dress, round_groups, stl_colours
from lagoonviz.core.data.spheres import icosphere


def test_a_solids_name_holds_its_colour(tmp_path):
    parts = [("hull #7c2f28", box((4, 2, 1), 0)), ("mast", box((1, 1, 1), 0)[:5])]
    write_stl(tmp_path / "a.stl", parts)
    count, colours = stl_colours(tmp_path / "a.stl")
    assert count == 17 == len(colours)
    np.testing.assert_allclose(colours[:12], np.tile(np.array([124, 47, 40]) / 255, (12, 1)))
    assert np.ptp(colours[12:]) < 0.05 and colours[12:].min() > 0.8  # light grey
    write_stl(tmp_path / "b.stl", parts[1:])
    assert stl_colours(tmp_path / "b.stl") == (5, None)


def test_a_binary_stl_has_none(tmp_path):
    corners = box((1, 1, 1), 0).astype("<f4")
    rows = b"".join(b"\0" * 12 + t.tobytes() + b"\0\0" for t in corners)
    data = b"solid with #ff0000".ljust(80, b"\0") + np.array([12], "<u4").tobytes() + rows
    (tmp_path / "a.stl").write_bytes(data)
    assert stl_colours(tmp_path / "a.stl") == (12, None)


def test_edges_stay_sharp_and_round_things_round():
    corners = box((2, 3, 4), 1).reshape(-1, 3)
    groups = round_groups(corners, np.arange(36).reshape(-1, 3))
    assert len(np.unique(groups)) == 24  # each of the 8 corners once per side
    ball, triangles = icosphere(3)
    assert len(np.unique(round_groups(ball, triangles))) == len(ball)


def test_the_hull_the_solver_computes_with_is_not_drawn_too(tmp_path):
    landing(tmp_path)
    made = dress(tmp_path, [40, 24, 12])
    assert made.shown == [False, True, True] and not made.plain
    assert made.colours[0] is None and made.colours[1].shape == (24, 3)
    assert made.colours[2] is None  # its STL names no colours
    # another file by now, no coral.txt, or fewer bodies than shapes: as they are
    assert dress(tmp_path, [40, 24, 13]) is None
    assert dress(tmp_path, [24]) is None
    assert dress(tmp_path / "none", [24, 12]) is None
    # a body of the fluid without a surface of its own is drawn
    text = (tmp_path / "coral.txt").read_text()
    (tmp_path / "coral.txt").write_text(text.replace("shape ship stl ship.stl\n", ""))
    assert dress(tmp_path, [40, 12]).shown == [True, True]


def test_the_bodies_of_a_store_are_painted(tmp_path):
    landing(tmp_path)
    store_bodies(tmp_path)
    session = Session()
    session.open_case(tmp_path)
    item = next(i for i in session.scene if i.kind == "body")
    session.set_time(1.0)
    mesh = session.data.load(item.id)
    assert mesh.n_triangles == 36 and len(mesh.paint) == mesh.n_points == 108
    np.testing.assert_allclose(mesh.paint[40], [1, 0, 0])  # the house, after the side's 36
    # flat sides: every point's normal is its triangle's
    p = mesh.points[mesh.triangles]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    face /= np.linalg.norm(face, axis=1)[:, None]
    np.testing.assert_allclose(mesh.normals, np.repeat(face, 3, axis=0), atol=1e-5)
    # a colour or material chosen for the item goes before its own
    assert session.data.display(item.id, mesh).paint is mesh.paint
    session.set_property(item.id, "solid_color", "#00ff00")
    assert session.data.display(item.id, mesh).paint is None
    session.set_property(item.id, "solid_color", "")
    session.set_property(item.id, "material", "wood")
    assert session.data.display(item.id, mesh).paint is None


def test_faces_are_all_there():
    assert len(FACES) == 12  # (the helper's box is closed)
    a = box((1, 1, 1), 0)
    volume = np.einsum("ij,ij->i", a[:, 0], np.cross(a[:, 1], a[:, 2])).sum() / 6
    assert abs(volume) == pytest.approx(1.0)
