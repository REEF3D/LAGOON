# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""CFD's free surface at its own outputs (P 180) in a store: the set cfd_fsf, other triangles
at every output, shown as the iso-surface of phi at 0 without a volume to cut."""

import numpy as np
import pytest
from lagoon_format.store import StoreWriter

from lagoonviz.core import Session
from lagoonviz.core.data.manager import is_water
from lagoonviz.core.data.reef3d import open_case

X, Y, Z = np.linspace(0.0, 1.0, 6), np.linspace(0.0, 0.2, 3), np.linspace(0.0, 0.5, 6)


def sheet(n, height):
    """n x 1 squares over the tank at a height, every triangle facing down (the water)."""
    x, y = np.meshgrid(np.linspace(0, 1, n + 1), [0.0, 0.2])
    points = np.stack([x.ravel(), y.ravel(), np.full(x.size, height)], 1).astype(np.float32)
    a = np.arange(n)
    b = a + n + 1
    triangles = np.concatenate([np.stack([a, b, a + 1], 1), np.stack([a + 1, b, b + 1], 1)])
    return points, triangles.astype(np.int32)


def run(folder, volume=True, moving=False):
    """The volume at 0 and 0.4 s, the surface every 0.1 s (none yet at the first)."""
    writer = StoreWriter.create(folder / "REEF3D_CFD.lagoon", solver="CFD")
    if volume:
        out = writer.add_output(
            *("volume", "cartesian", X, Y, {"phi": 1, "velocity": 3}),
            [((0, 0, 0), (6, 3, 6))],
            z=Z,
            moving=moving,
        )
        phi = np.broadcast_to(0.25 - Z[:, None, None], (6, 3, 6))
        still = {"motion": ((0, 0, 0), (1, 0, 0, 0))} if moving else {}
        for t in range(2):
            out.append(0.4 * t, t, [{"phi": phi, "velocity": np.zeros((6, 3, 6, 3))}], **still)
    surface = writer.particle_writer(
        "cfd_fsf",
        {
            "point_fields": {"velocity": (3, "float32")},
            "cells": "polys",
            "attributes": {"dataset": "cfd_fsf", "role": "water_surface"},
        },
    )
    for t in range(5):
        points, triangles = sheet(3 + t, 0.2 + 0.01 * t)
        if t == 0:
            points, triangles = points[:0], triangles[:0]
        ends = np.arange(1, len(triangles) + 1, dtype=np.int32) * 3
        velocity = np.tile(np.float32([t, 0, 0]), (len(points), 1))
        surface.append(0.1 * t, t, points, {"velocity": velocity}, triangles.ravel(), ends)
    writer.close()
    return folder


def surfaces(session):
    return {i.name: i for i in session.scene if i.kind == "iso_surface"}


def test_a_run_opens_with_the_surface_it_wrote(tmp_path):
    s = Session()
    s.open_case(run(tmp_path))
    found = surfaces(s)
    assert {n: i.visible for n, i in found.items()} == {
        "Free surface": True,
        "Free surface (from the volume)": False,
    }
    item = found["Free surface"]
    assert item.properties["dataset"] == "cfd_fsf" and is_water(item)
    np.testing.assert_allclose(s.data.timeline()[0], np.arange(5) * 0.1)
    s.set_time(0.2)
    mesh = s.data.load(item.id)
    assert mesh.n_triangles == 10
    np.testing.assert_allclose(mesh.points[:, 2], 0.22, atol=1e-6)
    np.testing.assert_allclose(mesh.point_data["velocity"][:, 0], 2.0)
    np.testing.assert_allclose(mesh.normals[:, 2], -1.0, atol=1e-6)
    shown = s.data.display(item.id, mesh)
    assert len(shown.triangles) == 10
    assert next(i for i in s.scene if i.kind == "case").name == tmp_path.name


def test_an_output_without_a_surface(tmp_path):
    s = Session()
    s.open_case(run(tmp_path))
    item = surfaces(s)["Free surface"]
    s.set_time(0.0)
    mesh = s.data.load(item.id)
    assert mesh.n_points == 0 and mesh.n_triangles == 0
    s.data.display(item.id, mesh)
    low, high = s.data.dataset(item.id).bounds()
    np.testing.assert_allclose((low[2], high[2]), 0.21, atol=1e-6)


def test_the_surface_alone(tmp_path):
    """A run with P 180 and no 3D output."""
    s = Session()
    s.open_case(run(tmp_path, volume=False))
    (item,) = surfaces(s).values()
    assert item.name == "Free surface" and item.visible
    assert s.data.load(item.id, 0.4).n_triangles == 14


def test_not_in_place_of_a_moving_tank(tmp_path):
    """REEF3D's surface stays at rest: the tank's own surface is shown."""
    s = Session()
    s.open_case(run(tmp_path, moving=True))
    assert {n: i.visible for n, i in surfaces(s).items()} == {
        "Free surface": True,
        "Free surface (P 180)": False,
    }


def test_other_variables_and_the_water_under_it(tmp_path):
    water = open_case(run(tmp_path)).datasets["cfd_fsf"]
    assert {"velocity", "elevation", "phi"} <= set(water.components)
    np.testing.assert_allclose(water.read(3, ["elevation"]).point_data["elevation"], 0.23)
    lines = water.read_iso(3, "elevation", 0.5)
    assert lines.n_triangles == 0
    with pytest.raises(ValueError, match="surface alone"):
        water.read_iso_volume(3, "phi", 0.0, 1e30)


def test_an_iso_surface_added_of_it(tmp_path):
    s = Session()
    s.open_case(run(tmp_path))
    assert "cfd_fsf" in [key for _, key, _ in s.data.addable("iso_surface")]
    assert "cfd_fsf" not in [key for _, key, _ in s.data.addable("slice")]
    item = s.scene.get(s.add_iso_surface(dataset="cfd_fsf"))
    assert item.properties["iso_by"] == "phi" and item.properties["iso_value"] == 0.0
