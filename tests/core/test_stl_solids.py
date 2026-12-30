# Architect: Hans Bihs
"""NHFLOW's solid.stl: placed as REEF3D places it (A 591 - A 593), drawn in the
set-up (A 590 direct forcing, B 230 porous), as a forcing solid before a run, as a
part of the porous body (B 230), and checked before a run (there, and ASCII)."""

import struct

import numpy as np
import pytest


def _stl(path, triangles, binary=False):
    """An STL file of triangles (n, 3, 3), facing as given."""
    triangles = np.asarray(triangles, float).reshape(-1, 3, 3)
    if binary:
        data = b"solid made by a test".ljust(80, b" ") + struct.pack("<I", len(triangles))
        for t in triangles:
            data += struct.pack("<12fH", 0, 0, 0, *t.ravel(), 0)
        path.write_bytes(data)
        return path
    lines = ["solid test"]
    for t in triangles:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {x:.9g} {y:.9g} {z:.9g}" for x, y, z in t]
        lines += ["endloop", "endfacet"]
    path.write_text("\n".join(lines + ["endsolid test"]) + "\n")
    return path


def _ell():
    """An L-shaped prism (not convex) as one closed surface: across x and z the foot
    0 - 4 by 0 - 1 and the leg 0 - 1 by 1 - 3, 0 - 1 in y; some faces turned in."""
    outline = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)]
    caps = [[(0, 0), (4, 0), (4, 1)], [(0, 0), (4, 1), (0, 1)]]
    caps += [[(0, 1), (1, 1), (1, 3)], [(0, 1), (1, 3), (0, 3)]]
    t = []
    for x, z in [(x, z) for cap in caps for x, z in cap]:
        t.append((x, 0.0, z))
    front = np.array(t).reshape(-1, 3, 3)
    back = front[:, ::-1].copy()
    back[..., 1] = 1.0
    sides = []
    for (x0, z0), (x1, z1) in zip(outline, outline[1:] + outline[:1], strict=True):
        a, b, c, d = (x0, 0, z0), (x1, 0, z1), (x1, 1, z1), (x0, 1, z0)
        sides += [(a, c, b), (a, d, c)]
    t = np.concatenate([front, back, np.array(sides, float)])
    t[::3] = t[::3][:, ::-1]  # some faces turned in: REEF3D does not mind
    return t


CTRL = "A 10 5\nB 201 0.4 0.2 1000.0 1.1\nB 202 0.3 0.42 0.9 1000.0 1.1\n"
CONTROL = "B 2 40 10 30\nB 10 -1.0 9.0 -1.0 2.0 0.0 4.0\n"


def _case(tmp_path, ctrl, triangles=None, binary=False):
    (tmp_path / "ctrl.txt").write_text(ctrl)
    (tmp_path / "control.txt").write_text(CONTROL)
    if triangles is not None:
        _stl(tmp_path / "solid.stl", triangles, binary)
    return tmp_path / "ctrl.txt"


def test_placed_as_reef3d_places_it(tmp_path):
    """Scaled (A 591), moved (A 592), then turned (A 593: φ, θ, ψ in degrees about
    x, y, z through a point, REEF3D's matrix); ASCII or binary read alike."""
    from lagoonviz.core.data.forcing import stl_placed

    t = np.array([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]], float)
    ctrl = _case(tmp_path, "A 10 5\nA 590 1\nA 591 2 2 2\nA 592 1 0 0\nA 593 1 0 0 0 0 90\n", t)
    placed = stl_placed(ctrl)
    # scaled and moved: (3, 0, 0), (1, 2, 0), (1, 0, 2); a quarter turn about z
    # through (1, 0, 0), anticlockwise seen from above
    np.testing.assert_allclose(placed[0], [[1, 2, 0], [-1, 0, 0], [1, 0, 2]], atol=1e-12)
    _stl(tmp_path / "solid.stl", t, binary=True)
    np.testing.assert_allclose(stl_placed(ctrl)[0], placed[0], atol=1e-6)
    # about x: φ 90 turns y into z
    (tmp_path / "ctrl.txt").write_text("A 10 5\nA 590 1\nA 593 0 0 0 90 0 0\n")
    np.testing.assert_allclose(stl_placed(ctrl)[0][1], [0, 0, 1], atol=1e-12)


def test_the_setup_draws_the_stl(tmp_path):
    from lagoonviz.core.data.setup import read_setup

    _case(tmp_path, CTRL + "A 590 1\nB 230 1\nA 592 0 0 0.5\n", _ell())
    setup = read_setup(tmp_path)
    marks = {m.code: m for m in setup.marks() if m.code in ("A 590", "B 230")}
    assert set(marks) == {"A 590", "B 230"}
    edges = marks["B 230"].segments
    # the L's 18 edges (the foot's top and the leg's side are one face each way)
    assert len(edges) >= 18
    assert np.isclose(edges[..., 2].max(), 3.5) and np.isclose(edges[..., 2].min(), 0.5)
    assert "porous STL" in marks["B 230"].legend
    (tmp_path / "solid.stl").unlink()
    setup = read_setup(tmp_path)
    assert not [m for m in setup.marks() if m.code in ("A 590", "B 230")]
    assert any("A 590" in n and "B 230" in n for n in setup.notes)


def test_a_forcing_stl_before_the_run(tmp_path):
    from lagoonviz.core.data.forcing import find_forcing, forcing_from_ctrl

    ctrl = _case(tmp_path, "A 10 5\nA 590 1\n", _ell())
    assert find_forcing(tmp_path) == ctrl
    points, triangles, skipped = forcing_from_ctrl(ctrl)
    assert len(triangles) == len(_ell()) and not skipped
    (tmp_path / "solid.stl").unlink()
    assert find_forcing(tmp_path) is None


def test_a_porous_stl_alone(tmp_path):
    """B 230 alone: the body is the STL, its faces on the bed expose nothing (B 203),
    its outside armour; faces turned in are turned out."""
    from lagoonviz.core.data.porous import find_porous, porous_from_ctrl, read_nhflow_porous

    ctrl = _case(tmp_path, CTRL + "B 230 1\n", _ell())
    body = read_nhflow_porous(ctrl)
    assert body.shapes == () and len(body.stl) == len(_ell())
    assert find_porous(tmp_path) == ctrl
    mesh = porous_from_ctrl(ctrl)
    t = mesh.points[mesh.triangles.astype(np.int64)].astype(float)
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    # the L's surface (its two sides, its ends, the tops, the leg above the foot and
    # the bottom, drawn but not exposed), not the faces where its two boxes meet
    whole = 2 * (4 * 1 + 1 * 2) + 1 * 3 + 1 * 1 + 3 * 1 + 1 * 1 + 1 * 2 + 4 * 1
    assert area.sum() == pytest.approx(whole, rel=1e-6)
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ahead = t.mean(axis=1) + 1e-3 * normal / np.linalg.norm(normal, axis=1)[:, None]
    x, y, z = ahead.T
    in_l = (0 < y) & (y < 1) & (0 < x) & (z > 0) & (((x < 4) & (z < 1)) | ((x < 1) & (z < 3)))
    assert not in_l.any()  # every face turned out
    # its outside armour (on the bed: what lies there, deeper)
    layer = mesh.point_data["layer"][mesh.triangles[:, 0]]
    assert set(layer[t[..., 2].max(axis=1) > 1e-9]) == {1.0}
    assert len(mesh.outlines) > 0


def test_a_porous_stl_with_shapes(tmp_path):
    """B 230 and a box: what the box covers of the STL and what the STL holds of the
    box is inside; the rest of both shows."""
    from lagoonviz.core.data.porous import porous_from_ctrl

    ctrl = _case(tmp_path, CTRL + "B 230 1\nB 210 3.0 6.0 0.0 1.0 0.0 1.0\n", _ell())
    mesh = porous_from_ctrl(ctrl)
    t = mesh.points[mesh.triangles.astype(np.int64)].astype(float)
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    # the L lengthened to x = 6 (its foot 6 long): its sides, ends, tops, the leg
    # above the foot and the bottom
    whole = 2 * (6 * 1 + 1 * 2) + 1 * 3 + 1 * 1 + 5 * 1 + 1 * 1 + 1 * 2 + 6 * 1
    assert area.sum() == pytest.approx(whole, rel=1e-6)
    # no faces left at x = 4 (where the box meets the STL's end)
    middle = t.mean(axis=1)
    assert not (np.isclose(middle[:, 0], 4.0) & (np.abs(t[..., 0] - 4.0).max(axis=1) < 1e-9)).any()


def test_the_input_check_on_the_stl(tmp_path):
    from lagoonviz.core.input_check import check_case

    _case(tmp_path, CTRL + "B 230 1\nA 590 1\nA 593 0 0 0 0 0 30\n", _ell(), binary=True)
    found = {(p.where, p.level): p.message for p in check_case(tmp_path).problems}
    assert "binary" in found[("solid.stl", "error")]
    # (REEF3D turned the second of the two wrongly up to December 2026)
    assert not any(where == "A 593" for where, _level in found)
    (tmp_path / "solid.stl").unlink()
    found = {(p.where, p.level): p.message for p in check_case(tmp_path).problems}
    assert "missing" in found[("solid.stl", "error")]


def test_a_porous_stl_with_the_run(tmp_path):
    """A run with B 230: the porous structures from ctrl.txt and solid.stl, and drawn
    again when the STL changes."""
    from reef3d_fixtures import make_run

    from lagoonviz.core import Session

    run = make_run(tmp_path / "nhflow", frames=2, print_interval=0.5, volume=False)
    with open(run / "ctrl.txt", "a") as ctrl:
        ctrl.write("A 10 5\nB 201 0.4 0.2 1000.0 1.1\nB 230 1\n")
    _stl(run / "solid.stl", _ell())
    s = Session()
    s.open_case(run)
    item = next(i for i in s.scene if i.kind == "structure" and i.name == "Porous structures")
    mesh = s.data.load(item.id)
    assert mesh.n_triangles and np.isclose(mesh.points[:, 2].max(), 3.0)
    dataset = s.data.dataset(item.id)
    import os
    import time

    _stl(run / "solid.stl", _ell() * [1, 1, 2])
    later = time.time() + 5
    os.utime(run / "solid.stl", (later, later))
    assert np.isclose(dataset.read(0).points[:, 2].max(), 6.0)
