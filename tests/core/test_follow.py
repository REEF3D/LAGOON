# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Cameras that go with a body (lagoonviz.core.follow), in shots, in films and by themselves."""

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core.follow import MOUNTS, camera, looking, mean_pose
from lagoonviz.core.shots import plan

VIEW = {"position": [0.0, -30.0, 10.0], "rotation": looking((0, -30, 10), (0, 0, 0)), "fov": 40.0}


def _ahead(state):
    """Where a camera looks."""
    x, y, z, w = state["rotation"]
    return -np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])


@pytest.fixture
def session(reef3d_run, tmp_path):
    """A kayak that goes along x at 3 m/s, then turns to y."""
    t = np.arange(0, 20, 0.05)
    yaw = np.where(t < 10, 0.0, np.minimum((t - 10) * 0.8, np.pi / 2))
    x = np.cumsum(3 * np.cos(yaw)) * 0.05
    y = np.cumsum(3 * np.sin(yaw)) * 0.05
    table = np.column_stack([t, x, y, 0 * t, 0.2 * np.sin(3 * t), 0 * t, yaw])
    path = tmp_path / "m.csv"
    np.savetxt(
        path, table, delimiter=",", header="t,x,y,z,roll [rad],pitch [rad],yaw [rad]", comments=""
    )
    made = Session()
    made.open_case(reef3d_run)
    made.add_moving_body(path, name="Kayak")
    made.set_camera(VIEW)
    return made


def _item(session):
    return next(i.id for i in session.scene if i.kind == "moving")


def test_looking():
    state = {"rotation": looking((3, 1, 2), (0, 5, 1))}
    way = np.array([-3, 4, -1]) / np.linalg.norm([-3, 4, -1])
    assert _ahead(state) == pytest.approx(way)
    assert _ahead({"rotation": looking((0, 0, 0), (-1, 0, 0))}) == pytest.approx([-1, 0, 0])


def test_the_mounts(session):
    item = _item(session)
    body = session.follower({"item": item})
    assert body.length == pytest.approx(3.5, abs=0.05)
    here = body.pose(5.0)[:3, 3]
    chase = camera(body, "chase", 5.0, VIEW, 0.0)
    assert chase["position"][0] < here[0] - 5 and chase["position"][2] > 2
    assert _ahead(chase)[0] > 0.85 and chase["fov"] == 40.0
    turned = camera(body, "chase", 18.0, VIEW, 0.0)
    assert _ahead(turned)[1] > 0.85  # it turned with the body
    side = camera(body, "side", 5.0, VIEW, 0.0)
    assert side["position"][1] < here[1] - 5  # on the side the view was on
    board = camera(body, "on board", 5.0, VIEW, 0.0)
    assert np.linalg.norm(np.subtract(board["position"], here)) < 3
    before = np.subtract(VIEW["position"], body.soft(0.0, 0.35)[:3, 3])
    along = camera(body, "as set", 18.0, VIEW, 0.0)
    offset = np.subtract(along["position"], body.soft(18.0, 0.35)[:3, 3])
    assert offset == pytest.approx(before, abs=0.05) and along["rotation"] == VIEW["rotation"]


def test_it_goes_softly(session):
    """The roll of the body is not the camera's, and it never jumps."""
    body = session.follower({"item": _item(session)})
    for mount in MOUNTS:
        at = np.array(
            [camera(body, mount, t, VIEW, 0.0)["position"] for t in np.arange(2, 18, 0.04)]
        )
        assert np.abs(np.diff(at, 2, axis=0)).max() < 0.03
    chase = [camera(body, "chase", t, VIEW, 0.0)["position"][2] for t in np.arange(2, 9, 0.1)]
    assert np.ptp(chase) < 1e-3


def test_shots_follow(session, tmp_path):
    item = _item(session)
    session.add_shot(2, 4, view=VIEW, follow=item)
    session.add_shot(2, 4, view=VIEW, follow={"item": item, "mount": "as set"})
    session.add_shot(2, 4, view=VIEW)
    pictures = plan(session.scene.shots, 10, session.follower)
    chase, along, still = (
        np.array([p.camera["position"] for p in pictures if p.shot == k]) for k in range(3)
    )
    assert np.diff(chase[:, 0]) == pytest.approx(0.3, abs=0.02)
    assert np.diff(along[:, 0]) == pytest.approx(0.3, abs=0.02) and not np.diff(still, axis=0).any()
    session.save(tmp_path / "s.lagoon-session")
    for back in (
        Session.open(tmp_path / "s.lagoon-session"),
        Session.from_script(session.to_script()),
    ):
        assert back.scene.shots == session.scene.shots
    session.change_shot(1, to=VIEW | {"position": [6.0, -20.0, 5.0]})
    one = session.scene.shots[1]
    ends = plan([one], 100, session.follower)
    assert ends[0].camera["position"] == pytest.approx(VIEW["position"], abs=0.05)
    assert ends[-1].camera["position"] == pytest.approx([6, -20, 5], abs=0.1)
    with pytest.raises(ValueError, match="no camera 'under'"):
        session.change_shot(0, follow={"item": item, "mount": "under"})
    session.remove_item(item)  # gone: the camera as without
    assert plan([session.scene.shots[0]], 10, session.follower)[-1].camera == VIEW


def test_the_view_follows_without_shots(session, tmp_path):
    item, events = _item(session), []
    session.scene.subscribe(lambda event, _id: events.append(event))
    assert session.bodies_to_follow() == [item] and session.camera_at(5.0) is None
    session.follow_body(item)
    assert "follow" in events and not session.stack.can_undo or session.scene.follow
    a, b = (session.camera_at(t)["position"][0] for t in (5.0, 6.0))
    assert b - a == pytest.approx(3.0, abs=0.1)
    session.save(tmp_path / "s.lagoon-session")
    back = Session.open(tmp_path / "s.lagoon-session")
    assert back.scene.follow == session.scene.follow
    assert Session.from_script(session.to_script()).scene.follow["item"] == item
    # as set: from the view as it is remembered
    session.set_time(5.0)
    session.follow_body(item, "as set")
    session.set_camera(VIEW)
    assert session.camera_at(5.0)["position"] == pytest.approx(VIEW["position"])
    assert session.camera_at(6.0)["position"][0] == pytest.approx(3.0, abs=0.1)
    session.add_camera_key(0.0)  # the camera path takes over
    assert session.scene.follow is None
    session.follow_body(item)
    assert not session.scene.camera_path
    session.follow_body(None)
    assert session.scene.follow is None and session.camera_at(5.0) is None
    with pytest.raises(ValueError, match="not a body"):
        session.follow_body("free_surface-1")


def test_a_body_of_a_run(tmp_path):
    """A floating body from the run's own files: its bow where it goes, its motion rigid."""
    from lagoonviz.core.follow import Follower

    corners = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    corners = (corners - (0.5, 0.5, 0.5)) * (4, 1, 1)
    faces = np.array(
        [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4)]
        + [(2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
    )

    class Mesh:
        def __init__(self, points):
            self.points, self.triangles = points, faces

    class Data:
        times = np.array([0.0, 1.0, 2.0])

        def __len__(self):
            return 3

        def read(self, index, _variables=None):
            return Mesh(corners - (2.0 * index, 0, 0))  # astern of x: it heads to -x

    data = Data()

    class Manager:
        dataset = staticmethod(lambda _item: data)
        dataset_times = staticmethod(lambda d: d.times)
        placed = staticmethod(lambda _item, points: points)

    class Item:
        kind, name = "body", "Ship"

    class Fake:
        pass

    fake = Fake()
    fake.data, fake.scene = Manager(), Fake()
    fake.scene.get = lambda _item: Item
    ship = Follower(fake, "body-1")
    assert ship.length == pytest.approx(4)
    pose = ship.pose(1.5)
    assert pose[:3, 0] == pytest.approx([-1, 0, 0], abs=1e-9)
    assert pose[:3, 3] == pytest.approx([-3, 0, 0], abs=1e-9)
    assert mean_pose([pose, pose], [1, 3]) == pytest.approx(pose)
