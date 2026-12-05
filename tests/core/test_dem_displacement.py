"""DEM elements coloured by how far each has moved since the first output."""

import numpy as np
from lagoon_format.store import StoreWriter

from lagoonviz.core.data.lagoon import store_datasets

TETRA = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)


def _store(path):
    writer = StoreWriter.create(path, "NHFLOW")
    dem = writer.particle_writer(
        "dem_dem",
        {
            "point_fields": {"id": (1, "int32"), "velocity": (3, "float32")},
            "cells": "polys",
            "attributes": {"role": "dem", "dataset": "dem_dem"},
        },
    )
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    connectivity = np.concatenate([faces.ravel(), faces.ravel() + 4])
    offsets = np.arange(3, 3 * 8 + 1, 3)
    for t in range(3):
        moved = TETRA + [2.0 * t, 0, 0]  # element 1 moves 2 m per output, element 0 stays
        points = np.vstack([TETRA + [10, 0, 0], moved])
        ids = np.repeat([0, 1], 4).astype(np.int32)
        dem.append(
            float(t),
            t,
            points,
            {"id": ids, "velocity": np.zeros((8, 3), np.float32)},
            connectivity,
            offsets,
        )
    writer.close()
    return path


def test_dem_elements_have_their_displacement(tmp_path):
    [dem] = [d for d in store_datasets(_store(tmp_path / "s.lagoon")) if d.role == "dem"]
    assert "displacement" in dem.components
    first = dem.read(0, ["displacement"]).point_data["displacement"]
    last = dem.read(2, ["displacement"]).point_data["displacement"]
    np.testing.assert_allclose(first, 0.0)
    np.testing.assert_allclose(last[:4], 0.0)  # the one that stayed
    np.testing.assert_allclose(last[4:], 4.0, rtol=1e-6)  # the one that moved 4 m


def test_session_colours_dem_by_displacement(tmp_path):
    from lagoonviz.core import Session

    run = tmp_path / "run"
    run.mkdir()
    (run / "ctrl.txt").write_text("A 10 5\n")
    _store(run / "REEF3D_NHFLOW.lagoon")
    s = Session()
    s.open_case(run)
    item = next(i for i in s.scene if i.kind == "dem")
    s.set_property(item.id, "variable", "displacement")
    s.set_time(2.0)
    mesh = s.data.load(item.id)
    assert mesh is not None and np.isclose(mesh.point_data["displacement"].max(), 4.0)


def test_displacement_since_a_later_time(tmp_path):
    """Only what moved after the stones settled: since t = 1 s, element 1 has moved 2 m."""
    from lagoonviz.core import Session

    run = tmp_path / "run"
    run.mkdir()
    (run / "ctrl.txt").write_text("A 10 5\n")
    _store(run / "REEF3D_NHFLOW.lagoon")
    s = Session()
    s.open_case(run)
    item = next(i for i in s.scene if i.kind == "dem")
    s.set_property(item.id, "variable", "displacement")
    s.set_property(item.id, "displacement_from", 1.0)
    s.set_time(2.0)
    mesh = s.data.load(item.id)
    np.testing.assert_allclose(mesh.point_data["displacement"][:4], 0.0)
    np.testing.assert_allclose(mesh.point_data["displacement"][4:], 2.0, rtol=1e-6)
    s.set_time(1.0)
    np.testing.assert_allclose(s.data.load(item.id).point_data["displacement"], 0.0, atol=1e-6)
    s.set_time(0.0)  # before the time it is counted from: nothing has moved yet
    np.testing.assert_allclose(s.data.load(item.id).point_data["displacement"], 0.0, atol=1e-6)
