# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Bodies from a file of their motion (lagoonviz.core.data.moving)."""

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core.data.moving import read_motion, turned

CSV = """t [s],x [m],y [m],z [m],roll [rad],pitch [rad],yaw [rad]
0.0,1.0,0.5,0.5,0,0,0
0.1,2.0,0.5,0.5,0,0,1.5707963
0.2,3.0,0.5,0.5,0,0.1,3.1415926
"""


@pytest.fixture
def motion(tmp_path):
    path = tmp_path / "run.csv"
    path.write_text(CSV)
    return path


def _stl(path, low, high):
    """A box as an ASCII STL."""
    c = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    c = np.asarray(low) + c * (np.asarray(high, float) - np.asarray(low))
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    lines = ["solid box"]
    for a, b, d, e in quads:
        for t in ((a, b, d), (a, d, e)):
            lines += ["facet normal 0 0 0", "outer loop"]
            lines += ["vertex {} {} {}".format(*c[k]) for k in t]
            lines += ["endloop", "endfacet"]
    path.write_text("\n".join([*lines, "endsolid box"]))
    return path


def test_the_turns_are_right_handed():
    ahead, port, up = np.eye(3)
    assert np.allclose(turned(0, 0, np.pi / 2) @ ahead, port)  # yaw: to port
    assert np.allclose(turned(0, np.pi / 2, 0) @ ahead, -up)  # pitch: bow down
    assert np.allclose(turned(np.pi / 2, 0, 0) @ port, up)  # roll: port side up


def test_tables_of_all_sorts(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("# from the basin\n# time surge heave pitch\n0 0 0 0\n1 2 0.5 90\n0.5 1 0 0\n")
    found = read_motion(path)
    assert found.times.tolist() == [0, 0.5, 1]  # in order of time
    assert found.places[-1].tolist() == [2, 0, 0.5]  # no sway: 0
    assert found.angles[-1] == pytest.approx([0, np.pi / 2, 0])  # degrees without a unit
    assert read_motion(path, "radians").angles[-1, 1] == pytest.approx(90 % (2 * np.pi))
    path.write_text("t;x;y;z;psi [deg]\n0;0;0;0;350\n1;0;0;0;10\n")  # through north
    assert read_motion(path).at(0.5)[:3, 0] == pytest.approx([1, 0, 0], abs=1e-9)
    path.write_text("1 2 3\n4 5 6\n")
    with pytest.raises(ValueError, match="names the columns"):
        read_motion(path)
    path.write_text("t,x\nnothing,here\n")
    with pytest.raises(ValueError, match="no rows"):
        read_motion(path)


def test_a_body_moves_through_a_run(reef3d_run, motion, tmp_path):
    session = Session()
    case = session.open_case(reef3d_run)
    times = session.data.timeline()[0]
    box = _stl(tmp_path / "box.stl", (-1, -0.2, -0.1), (1, 0.2, 0.3))
    item = session.add_moving_body(motion, box, name="Box", move_z=1.0)
    data = session.data
    assert np.array_equal(data.timeline()[0], times)  # its rows are no outputs of the run
    assert data.dataset(item).label == "moving body (run.csv)"

    def middle(t):
        return np.asarray(data.load(item, t).points, float).mean(axis=0)

    assert middle(0.0) == pytest.approx([1, 0.5, 1.6])
    assert middle(0.1) == pytest.approx([2, 0.5, 1.6])
    assert np.ptp(data.load(item, 0.1).points, axis=0) == pytest.approx([0.4, 2, 0.4], abs=1e-5)
    assert middle(-1.0) == pytest.approx(middle(0.0))  # before it starts: where it will
    assert data.dataset(item).pose(0.05)[0, 3] == pytest.approx(1.5)
    session.set_property(item, "time_shift", 0.1)
    assert middle(0.1) == pytest.approx([1, 0.5, 1.6])
    # with the session, and in its script; and not taken for a body of the run
    session.save(tmp_path / "s.lagoon-session")
    for back in (
        Session.open(tmp_path / "s.lagoon-session"),
        Session.from_script(session.to_script()),
    ):
        assert back.scene.get(item).properties["motion"] == str(motion)
        assert back.data.load(item, 0.1).points.mean(axis=0) == pytest.approx([1, 0.5, 1.6])
    assert data.case(case).by_role("body") is None
    assert all(not key.startswith("moving") for key in data.dataset_choices(case))


def test_what_is_wrong_is_said(reef3d_run, motion, tmp_path, caplog):
    session = Session()
    with pytest.raises(ValueError, match="no case"):
        session.add_moving_body(motion)
    session.open_case(reef3d_run)
    with pytest.raises(FileNotFoundError):
        session.add_moving_body(tmp_path / "none.csv")
    assert not [i for i in session.scene if i.kind == "moving"]
    item = session.add_item("moving")  # from the menu: its file is still to be chosen
    assert session.data.dataset(item) is None and session.data.load(item) is None
    session.set_property(item, "motion", str(reef3d_run / "ctrl.txt"))
    for _ in range(3):
        assert session.data.dataset(item) is None
    assert sum("moving body" in r.message for r in caplog.records) == 1
    session.set_property(item, "motion", str(motion))
    assert session.data.dataset(item).recipe.shape == "kayak"


def test_the_drawn_kayak_is_where_its_mesh_is():
    from lagoonviz.core import craft

    rest, faces = craft.kayak_shape()
    assert np.ptp(rest[:, 0]) == pytest.approx(3.5, abs=0.05) and rest[:, 2].min() < -0.1
    frame = np.eye(4)
    frame[:3, :3], frame[:3, 3] = turned(0.3, -0.1, 2.0), (200.0, -90.0, 4.0)
    now = rest @ frame[:3, :3].T + frame[:3, 3]
    assert np.allclose(craft.whole(rest, faces)[0].moved(now), frame, atol=1e-6)
