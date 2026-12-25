# Architect: Hans Bihs
"""CFD between outputs: the level set taken along with the flow, the surface cut from it."""

import numpy as np
import pytest
from reef3d_fixtures import make_run, write_parallel, write_piece
from test_cfd_amr import cfd_amr_case

from lagoonviz.core import Session
from lagoonviz.core.convert import convert
from lagoonviz.core.data import volume_between
from lagoonviz.core.data.reef3d import open_case
from lagoonviz.core.data.volume_between import explained, read_between

X, Y, Z = np.linspace(0, 12, 61), np.linspace(0, 0.4, 3), np.linspace(0, 3, 31)
LENGTH, HEIGHT, LEVEL = 6.0, 0.5, 2.0
K = 2 * np.pi / LENGTH
OMEGA = np.sqrt(9.81 * K)  # a period of 1.96 s
STEP = 0.25


def eta(x, t):
    return LEVEL + 0.5 * HEIGHT * np.cos(K * x - OMEGA * t)


def _wave(x, z, t):
    """The level set and the flow of a deep water wave, and the air above going the other
    way."""
    phi = (eta(x, t) - z) * np.cos(np.arctan(0.5 * HEIGHT * K * np.sin(K * x - OMEGA * t)))
    decay = 0.5 * HEIGHT * OMEGA * np.exp(-K * np.abs(z - LEVEL))
    way = np.where(phi > 0, 1.0, -1.0)
    u, w = way * decay * np.cos(K * x - OMEGA * t), decay * np.sin(K * x - OMEGA * t)
    return phi, u, w


def _drop(x, z, t):
    """A drop of 0.6 m thrown across still air at 4 m/s: a metre from output to output."""
    phi = 0.3 - np.hypot(x - 2 - 4 * t, z - 1.5 - t + 4.905 * t * t)
    return phi, np.full_like(x, 4.0), np.full_like(x, 1.0) - 9.81 * t


def cfd_run(root, flow=_wave, frames=7, step=STEP, vof=False):
    folder = root / "REEF3D_CFD_VTU"
    folder.mkdir(parents=True)
    (root / "ctrl.txt").write_text(f"A 10 6\nP 10 1\nP 30 {step}\n" + "F 80 4\n" * vof)
    for frame in range(frames):
        names = []
        for rank, xs in enumerate((X[:31], X[30:])):
            z, y, x = (a.ravel() for a in np.meshgrid(Z, Y, xs, indexing="ij"))
            phi, u, w = flow(x, z, frame * step)
            data = {
                "velocity": np.stack([u, 0 * u, w], 1).astype(np.float32),
                "pressure": (9810 * (LEVEL - z)).astype(np.float32),
                "phi": phi.astype(np.float32),
            }
            if vof:  # the phase marker REEF3D wrote as phi
                data["VOF"] = np.clip(phi / 0.1 + 0.5, 0, 1).astype(np.float32)
                full = (data["VOF"] > 0.999).astype(float) - (data["VOF"] < 0.001)
                data["phi"] = np.where(full != 0, full, phi).astype(np.float32)
            nx, ny = len(xs), len(Y)
            k, j, i = np.meshgrid(*(np.arange(len(a) - 1) for a in (Z, Y, xs)), indexing="ij")
            n = ((k * ny + j) * nx + i).ravel()
            up = nx * ny
            cells = np.stack([n, n + 1, n + nx + 1, n + nx], 1)
            cells = np.concatenate([cells, cells + up], 1)
            name = f"REEF3D-CFD-{frame:08d}-{rank + 1:06d}.vtu"
            write_piece(
                folder / name, "UnstructuredGrid",
                np.stack([x, y, z], 1).astype(np.float32), data, cells.ravel(),
                np.arange(1, len(cells) + 1) * 8, np.full(len(cells), 12, np.uint8),
            )  # fmt: skip
            names.append(name)
        parts = {n: (v.shape[1] if v.ndim == 2 else 1) for n, v in data.items()}
        write_parallel(folder / f"REEF3D-CFD-{frame:08d}.pvtu", "UnstructuredGrid", names, parts)
    return root


def volume(root):
    return next(d for d in open_case(root).datasets.values() if d.role == "volume")


def off(mesh, t):
    """How far a free surface is from the wave (away from the ends)."""
    x, z = mesh.points[:, 0], mesh.points[:, 2]
    inside = (x > 1.5) & (x < 10.5)
    return float(np.abs(z - eta(x, t))[inside].max())


def test_the_free_surface_follows_the_wave(tmp_path):
    d = volume(cfd_run(tmp_path / "run"))
    for share in (0.25, 0.5, 0.75):
        t = (2 + share) * STEP
        mesh = read_between(
            d, 2, share, STEP, "read_iso", "phi", 0.0, ["velocity", "pressure"], water_side=True
        )
        assert off(mesh, t) < 0.02
        held = d.read_iso(2, "phi", 0.0, [])
        assert off(held, t) > 4 * off(mesh, t)
        # its colours are the water's there, not the air's
        x = mesh.points[:, 0]
        u = 0.5 * HEIGHT * OMEGA * np.cos(K * x - OMEGA * t)
        inside = (x > 1.5) & (x < 10.5)
        assert np.abs(mesh.point_data["velocity"][:, 0] - u)[inside].mean() < 0.15
    # one closed sheet across the two ranks, as at an output
    assert mesh.n_triangles == pytest.approx(held.n_triangles, rel=0.1)
    assert explained(d, 2)
    # at the outputs themselves: theirs
    same = read_between(d, 2, 1e-9, STEP, "read_iso", "phi", 0.0, [])
    assert off(same, 2 * STEP) < off(held, 2 * STEP) + 1e-3


def test_a_drop_flies_and_does_not_fade(tmp_path):
    d = volume(cfd_run(tmp_path / "run", _drop, frames=3))
    mesh = read_between(d, 0, 0.5, STEP, "read_iso", "phi", 0.0, [])
    middle = 0.5 * (mesh.points.min(0) + mesh.points.max(0))
    t = 0.5 * STEP
    assert middle[0] == pytest.approx(2 + 4 * t, abs=0.06)
    assert middle[2] == pytest.approx(1.5 + t - 4.905 * t * t, abs=0.06)
    assert np.ptp(mesh.points[:, 0]) == pytest.approx(0.6, abs=0.1)


def _sheet(x, z, t):
    """A sheet of water 0.4 m thin, 3 m/s fast, rising at 0.8 m/s through still air."""
    phi = 0.2 - np.abs(z - 1.2 - 0.8 * t)
    wet = np.clip(phi / 0.1 + 0.5, 0, 1)  # (the velocity across the interface)
    return phi, 3.0 * wet, 0.8 * wet


def test_a_thin_sheet_keeps_its_colours(tmp_path):
    """They paled between the outputs: a film flickered from output to output."""
    d = volume(cfd_run(tmp_path / "run", _sheet, frames=3))
    at = d.read_iso(0, "phi", 0.0, ["velocity"], water_side=True).point_data["velocity"][:, 0]
    for share in (0.1, 0.5, 0.9):
        mesh = read_between(
            d, 0, share, STEP, "read_iso", "phi", 0.0, ["velocity"], water_side=True
        )
        assert mesh.point_data["velocity"][:, 0].mean() == pytest.approx(at.mean(), rel=0.03)


def test_outputs_too_far_apart_are_a_guess(tmp_path):
    d = volume(cfd_run(tmp_path / "run", frames=3, step=0.9))  # two a period
    read_between(d, 0, 0.5, 0.9, "read_iso", "phi", 0.0, [])
    assert not explained(d, 0)


def test_the_water_and_cuts_through_it(tmp_path):
    d = volume(cfd_run(tmp_path / "run"))
    t = 2.5 * STEP
    water = read_between(d, 2, 0.5, STEP, "read_iso_volume", "phi", 0.0, 1e3, ["velocity"])
    top = water.points[water.points[:, 2] > 1.5]
    inside = (top[:, 0] > 1.5) & (top[:, 0] < 10.5)
    assert (top[:, 2] - eta(top[:, 0], t))[inside].max() < 0.02
    assert water.points[:, 2].min() == 0.0  # down to the bed
    cut = read_between(d, 2, 0.5, STEP, "read_slice", 1, 0.2, ["phi"])
    x, z = cut.points[:, 0], cut.points[:, 2]
    near = (np.abs(z - eta(x, t)) < 0.2) & (x > 1.5) & (x < 10.5)
    assert np.abs(cut.point_data["phi"] - _wave(x, z, t)[0])[near].max() < 0.03
    lines = read_between(
        d, 2, 0.5, STEP, "read_streamlines", "velocity", 1, 0.2, 20, ["velocity"], "volume"
    )
    assert lines.segments is not None and len(lines.segments)


def test_of_a_large_volume_the_levels_around_the_surface(tmp_path, monkeypatch):
    whole = volume(cfd_run(tmp_path / "run"))
    args = (2, 0.5, STEP, "read_iso", "phi", 0.0, ["pressure"])
    expected = read_between(whole, *args, water_side=True)
    monkeypatch.setattr(volume_between, "LARGE", 0)
    part = volume(tmp_path / "run")
    mesh = read_between(part, *args, water_side=True)
    np.testing.assert_allclose(mesh.points, expected.points, atol=1e-5)
    kept = volume_between._kept(part).found
    assert [k[0] for k in kept] == ["surface", "skin", "skin"]  # (the outputs whole are not kept)
    levels = len(kept["surface", 2][1].a.base.axes[2])
    assert levels < len(Z)


def test_a_store_and_a_plic_run(tmp_path):
    root = cfd_run(tmp_path / "vof", vof=True)
    d = volume(root)
    mesh = read_between(d, 2, 0.5, STEP, "read_iso", "VOF", 0.5, [])
    assert off(mesh, 2.5 * STEP) < 0.05
    root = cfd_run(tmp_path / "store")
    convert(root)
    store = next(d for d in open_case(root).datasets.values() if d.source == "lagoon")
    mesh = read_between(store, 2, 0.5, STEP, "read_iso", "phi", 0.0, ["velocity"])
    assert off(mesh, 2.5 * STEP) < 0.02


def test_refined_blocks(tmp_path):
    """The blocks of the nearer output, their values between: finer, without cracks."""
    d = volume(cfd_amr_case(tmp_path))
    assert hasattr(d, "blocks")
    at = d.read_iso(0, "phi", 0.0, ["level"], grid_lines=False)
    mesh = read_between(d, 0, 0.3, 0.5, "read_iso", "phi", 0.0, ["level"], grid_lines=False)
    assert set(np.unique(mesh.point_data["level"])) == {0.0, 1.0, 2.0}

    def rim(mesh):
        a, b, c = mesh.triangles.T
        edges = np.sort(np.stack([[a, b], [b, c], [c, a]]).transpose(0, 2, 1).reshape(-1, 2), 1)
        return int((np.unique(edges, axis=0, return_counts=True)[1] == 1).sum())

    assert rim(mesh) <= 1.15 * rim(at)


def test_a_sigma_grid_moves_with_its_points(tmp_path):
    d = volume(make_run(tmp_path / "run", solver="NHFLOW", frames=3, print_interval=0.5))
    a, b = (d.read_iso(n, "pressure", 9000.0, []) for n in (0, 1))
    mesh = read_between(d, 0, 0.5, 0.5, "read_iso", "pressure", 9000.0, [])
    middle = 0.5 * (a.points[:, 2].mean() + b.points[:, 2].mean())
    assert mesh.points[:, 2].mean() == pytest.approx(middle, abs=0.02)


def test_films_and_views_ask_for_it(tmp_path):
    session = Session()
    session.open_case(cfd_run(tmp_path / "run"))
    data = session.data
    water = next(i.id for i in session.scene if i.kind == "iso_surface")
    session.set_property(water, "variable", "velocity")
    data.start_between(0.04)
    key = data.drawn_key(water, 2.4 * STEP)
    assert key.index == 2 and key.share == pytest.approx(0.4)
    assert off(data.load_drawn(water, 2.4 * STEP), 2.4 * STEP) < 0.02
    assert data.between_note() == ""
    # of a calculated field too
    case = next(i.id for i in session.scene if i.kind == "case")
    session.set_property(case, "calculated", "ke = 0.5 * rho * mag(velocity)**2")
    item = session.add_iso_surface(iso_by="ke", iso_value=150.0, variable="ke")
    assert data.load_drawn(item, 2.4 * STEP).n_points
    # what goes wrong leaves the output, and is said
    data.start_between(0.04)
    broken = tmp_path / "run" / "REEF3D_CFD_VTU" / "REEF3D-CFD-00000005-000001.vtu"
    broken.write_bytes(broken.read_bytes()[:2000])
    for share in (0.3, 0.6):
        mesh = data.load_drawn(water, (4 + share) * STEP)
        assert off(mesh, 4 * STEP) < 0.02
    assert "from output to output" in data.between_note()


def _bounce(x, z, t):
    """A drop that flies to a wall at 4 m/s, turns there at 0.7 of the way to the next output
    and comes back: other than on the one curve with both its velocities."""
    turn = 0.7 * STEP
    at = 8.0 + 4 * min(t, 2 * turn - t)
    phi = 0.4 - np.hypot(x - at, z - 1.5)
    return phi, np.full_like(x, 4.0 if t < turn else -4.0), np.zeros_like(x)


def test_water_that_hits_something_between_the_outputs(tmp_path):
    """It runs on as it was before, and comes as it is after."""
    d = volume(cfd_run(tmp_path / "run", _bounce, frames=2))
    for share, at in ((0.2, 8.2), (0.3, 8.3), (0.85, 8.55)):
        mesh = read_between(d, 0, share, STEP, "read_iso", "phi", 0.0, [])
        middle = 0.5 * (mesh.points[:, 0].min() + mesh.points[:, 0].max())
        assert middle == pytest.approx(at, abs=0.1)
        assert np.ptp(mesh.points[:, 0]) == pytest.approx(0.8, abs=0.1)


def test_no_wrinkles_where_two_outputs_disagree(tmp_path):
    """The flow carried into the air jumps where another water is the nearest: two sheets
    that run against each other came out crumpled."""

    def sheets(x, z, t):
        low, high = 0.8 + 1.2 * t - z, z - (2.0 - 1.2 * t)
        phi = np.maximum(low, high)
        up = np.where(low > high, 1.2, -1.2)
        return phi, np.where(low > high, 3.0, -3.0), up

    d = volume(cfd_run(tmp_path / "run", sheets, frames=2))
    mesh = read_between(d, 0, 0.5, STEP, "read_iso", "phi", 0.0, [])
    x, z = mesh.points[:, 0], mesh.points[:, 2]
    inside = (x > 1.5) & (x < 10.5)
    lower = z < 1.4
    assert np.abs(z - 0.95)[inside & lower].max() < 0.02
    assert np.abs(z - 1.85)[inside & ~lower].max() < 0.02
    flow = volume_between._flow(d, 0, STEP, {"phi", "velocity"}, True)
    going = flow.a.base.fields["going"][..., 0]
    assert going.max() > 2.5 and going.min() < -2.5  # (in the water as it is)
    assert np.abs(np.diff(going, axis=0)).max() < 2.5  # not from 3 to -3 in one cell


def test_arrows_turn_and_keep_their_length():
    a, b = np.array([[1.0, 0, 0], [2.0, 0, 0]]), np.array([[0, 0, 1.0], [-2.0, 0, 0]])
    half = volume_between.mixed(a, b, np.full(2, 0.5, np.float32))
    np.testing.assert_allclose(half[0], [0.7071, 0, 0.7071], atol=1e-3)
    np.testing.assert_allclose(half[1], 0.0, atol=1e-6)  # (turned round: through nothing)
    np.testing.assert_allclose(volume_between.mixed(a, b, np.zeros(2, np.float32)), a)


@pytest.mark.parametrize("with_volume", (True, False))
def test_the_surface_reef3d_wrote_itself(tmp_path, with_volume):
    """P 180: other triangles at every output and no volume to cut, moved all the same."""
    from lagoon_format.store import StoreWriter

    d = volume(cfd_run(tmp_path / "run"))
    writer = StoreWriter.create(tmp_path / "store" / "REEF3D_CFD.lagoon", solver="CFD")
    if with_volume:
        box = [((0, 0, 0), (len(X), len(Y), len(Z)))]
        out = writer.add_output(*("volume", "cartesian", X, Y, {"phi": 1, "velocity": 3}), box, z=Z)
        z, _, x = np.meshgrid(Z, Y, X, indexing="ij")
        phi, u, w = _wave(x, z, 0.0)
        out.append(0.0, 0, [{"phi": phi, "velocity": np.stack([u, 0 * u, w], -1)}])
    surface = writer.particle_writer(
        "cfd_fsf",
        {
            "point_fields": {"velocity": (3, "float32")},
            "cells": "polys",
            "attributes": {"dataset": "cfd_fsf", "role": "water_surface"},
        },
    )
    for n in range(5):
        mesh = d.read_iso(n, "phi", 0.0, ["velocity"], grid_lines=False)
        ends = np.arange(1, mesh.n_triangles + 1, dtype=np.int32) * 3
        flow = {"velocity": mesh.point_data["velocity"]}
        corners = mesh.triangles.astype(np.int32).ravel()
        surface.append(STEP * n, n, mesh.points.astype(np.float32), flow, corners, ends)
    writer.close()
    session = Session()
    session.open_case(tmp_path / "store")
    data = session.data
    item = next(i.id for i in session.scene if i.properties.get("dataset") == "cfd_fsf")
    session.set_property(item, "variable", "velocity")
    data.start_between(0.04)
    t = 2.5 * STEP
    mesh = data.load_drawn(item, t)
    assert off(mesh, t) < 0.03 < off(data.load(item, 2 * STEP), t)
    assert np.isfinite(mesh.point_data["velocity"]).all()
    assert data.between_note() == ""
