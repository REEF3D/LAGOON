"""Rocks for the eye on porous structures (LAGOON_rocks.npz in a case folder)."""

import numpy as np

from lagoonviz.core.data.reef3d import (
    BoatsDataset,
    MarinaDataset,
    RocksDataset,
    open_case,
    rocks_mesh,
)

CUBE = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)], float)


def _cube_triangles() -> np.ndarray:
    from scipy.spatial import ConvexHull

    hull = ConvexHull(CUBE)
    tri = hull.simplices.copy()
    for k, s in enumerate(tri):  # facing out
        normal = np.cross(CUBE[s[1]] - CUBE[s[0]], CUBE[s[2]] - CUBE[s[0]])
        if normal @ CUBE[s[0]] < 0:
            tri[k] = s[[0, 2, 1]]
    return tri


def _write(path, centres, rotations):
    tri = _cube_triangles()
    np.savez(
        path,
        points=CUBE.astype(np.float32),
        triangles=tri.astype(np.int32),
        shape_point_start=np.array([0, 8]),
        shape_triangle_start=np.array([0, len(tri)]),
        shape=np.zeros(len(centres), np.int16),
        centre=np.asarray(centres, float),
        rotation=np.asarray(rotations, np.float32),
    )


def test_rocks_mesh_places_each_rock(tmp_path):
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)  # 90 degrees about z
    _write(tmp_path / RocksDataset.FILE, [[10, 20, -1], [0, 0, 0]], [turn, np.eye(3)])
    mesh = rocks_mesh(tmp_path / RocksDataset.FILE)
    assert mesh.points.shape == (16, 3) and mesh.triangles.shape == (24, 3)
    assert np.allclose(mesh.points[:8].mean(axis=0), [10, 20, -1])
    p = mesh.points.astype(float)
    a, b, c = p[mesh.triangles[:12, 0]], p[mesh.triangles[:12, 1]], p[mesh.triangles[:12, 2]]
    o = np.array([10, 20, -1])
    volume = np.einsum("ij,ij->i", a - o, np.cross(b - o, c - o)).sum() / 6
    assert np.isclose(volume, 1.0)  # facing out after the turn too
    assert mesh.normals is not None


def test_case_opens_with_its_rocks(tmp_path):
    (tmp_path / "ctrl.txt").write_text("A 10 5\n")
    _write(tmp_path / RocksDataset.FILE, [[0, 0, 0]], [np.eye(3)])
    case = open_case(tmp_path)
    rocks = [d for d in case.datasets.values() if d.role == "rocks"]
    assert len(rocks) == 1 and rocks[0].key == "lagoon_rocks"
    assert case.main_datasets().get("rocks") is rocks[0]


def test_session_shows_the_rocks_as_rock(tmp_path):
    from lagoonviz.core.session import Session

    (tmp_path / "ctrl.txt").write_text("A 10 5\n")
    _write(tmp_path / RocksDataset.FILE, [[0, 0, 0], [3, 0, 0]], [np.eye(3), np.eye(3)])
    session = Session()
    session.open_case(tmp_path)
    [item] = [i for i in session.scene if i.kind == "dem"]
    assert item.properties.get("dataset") == "lagoon_rocks"
    mesh = session.data.load(item.id)
    assert mesh is not None and len(mesh.points) == 16


def test_case_opens_with_rocks_and_boats(tmp_path):
    from lagoonviz.core.session import Session

    (tmp_path / "ctrl.txt").write_text("A 10 5\n")
    _write(tmp_path / RocksDataset.FILE, [[0, 0, 0]], [np.eye(3)])
    _write(tmp_path / BoatsDataset.FILE, [[5, 0, 0], [9, 0, 0]], [np.eye(3), np.eye(3)])
    case = open_case(tmp_path)
    boats = [d for d in case.datasets.values() if d.role == "boats"]
    assert len(boats) == 1 and boats[0].key == "lagoon_boats"
    shown = case.main_datasets()
    assert shown.get("boats") is boats[0] and shown.get("rocks") is not None
    session = Session()
    session.open_case(tmp_path)
    items = {i.properties.get("dataset"): i for i in session.scene if i.kind == "dem"}
    assert set(items) >= {"lagoon_rocks", "lagoon_boats"}
    mesh = session.data.load(items["lagoon_boats"].id)
    assert mesh is not None and len(mesh.points) == 16


def test_case_opens_with_its_marina(tmp_path):
    from lagoonviz.core.session import Session

    (tmp_path / "ctrl.txt").write_text("A 10 5\n")
    _write(tmp_path / BoatsDataset.FILE, [[5, 0, 0]], [np.eye(3)])
    _write(tmp_path / MarinaDataset.FILE, [[0, 0, 0], [2, 0, 0], [4, 0, 0]], [np.eye(3)] * 3)
    case = open_case(tmp_path)
    shown = case.main_datasets()
    assert shown.get("marina") is not None and shown["marina"].key == "lagoon_marina"
    assert shown.get("boats") is not None
    session = Session()
    session.open_case(tmp_path)
    items = {i.properties.get("dataset"): i for i in session.scene if i.kind == "dem"}
    assert items["lagoon_marina"].properties.get("material") == "wood"
    mesh = session.data.load(items["lagoon_marina"].id)
    assert mesh is not None and len(mesh.points) == 24
