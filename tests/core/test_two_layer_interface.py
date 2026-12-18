"""FNPF's two-layer model (A 450): the interface between the layers as an item."""

import numpy as np
import pytest
from lagoon_format.store import StoreWriter, sigma_heights

from lagoonviz.core import Session

NX, NY = 41, 2
WD, HU = 0.5, 0.1  # still water depth, upper layer thickness
BLOCKS = [((0, 0), (21, NY)), ((20, 0), (21, NY))]


def _trough(x, t):
    return -0.02 / np.cosh((x - 1.0 - 0.2 * t) / 0.3) ** 2


def _write(root, volume):
    """A 2D FNPF run as REEF3D writes it with A 450: bed, interface, free surface and,
    with P 30 (``volume``), the volume of the two-layer grid (Fi, velocity, layer)."""
    x = np.linspace(0.0, 4.0, NX)
    y = np.array([0.0, 0.02])
    writer = StoreWriter.create(root / "REEF3D_FNPF.lagoon", solver="FNPF")
    bed = writer.add_output("bed", "surface", x, y, {"depth": 1}, BLOCKS)
    interface = writer.add_output(
        "interface", "surface", x, y, {"eta_l": 1, "velocity_upper": 3}, BLOCKS
    )
    surface = writer.add_output("free_surface", "surface", x, y, {"eta": 1}, BLOCKS)
    sigma = np.array([0.0, 0.4, 0.8, 0.8, 0.9, 1.0])  # the interface twice: each layer's
    fields = {"velocity": 3, "Fi": 1, "layer": 1}
    vol = writer.add_output("volume", "sigma", x, y, fields, BLOCKS, sigma=sigma) if volume else None
    for t in range(3):
        etal = np.tile(_trough(x, t), (NY, 1))
        eta = -0.025 * etal
        b, i, s = [], [], []
        for (i0, _), (nx_b, _) in BLOCKS:
            w = slice(i0, i0 + nx_b)
            b.append({"z": np.zeros((NY, nx_b)), "depth": np.full((NY, nx_b), WD)})
            i.append(
                {
                    "z": WD - HU + etal[:, w],
                    "eta_l": etal[:, w],
                    "velocity_upper": np.zeros((NY, nx_b, 3)),
                }
            )
            s.append({"z": WD + eta[:, w], "eta": eta[:, w]})
        if t == 0:
            bed.append(0.0, 0, b)
        interface.append(float(t), t, i)
        surface.append(float(t), t, s)
        if vol is not None:
            top = WD + eta
            z = sigma_heights(np.zeros_like(top), top, sigma)
            u = np.where(np.arange(len(sigma))[:, None, None] >= 3, 0.02, -0.005) + 0 * z
            vel = np.stack([u, 0 * u, 0 * u], axis=-1)
            layer = (np.arange(len(sigma))[:, None, None] >= 3) + 0 * z
            columns = []
            for (i0, _), (nx_b, _) in BLOCKS:
                w = slice(i0, i0 + nx_b)
                columns.append(
                    {
                        "z_bed": np.zeros((NY, nx_b)),
                        "z_surface": top[:, w],
                        "velocity": vel[:, :, w],
                        "Fi": 0 * z[:, :, w],
                        "layer": layer[:, :, w],
                    }
                )
            vol.append(float(t), t, columns)
    writer.close()
    return root


@pytest.fixture
def case(tmp_path):
    return _write(tmp_path, volume=False)


@pytest.fixture
def case_with_volume(tmp_path):
    return _write(tmp_path, volume=True)


def test_opening_the_case_shows_the_interface(case):
    session = Session()
    session.open_case(str(case))
    kinds = {session.scene.get(i).kind: i for i in session.scene.ids()}
    assert "interface" in kinds
    item = session.scene.get(kinds["interface"])
    assert item.properties["variable"] == "eta_l"
    assert item.properties["colormap"] == "balance"
    # between the bed and the free surface, in drawing order
    order = session.data.data_items()
    assert order.index(kinds["bathymetry"]) < order.index(kinds["interface"])
    assert order.index(kinds["interface"]) < order.index(kinds["free_surface"])


def test_the_interface_moves_with_the_wave(case):
    session = Session()
    session.open_case(str(case))
    session.set_time(2.0)
    mesh = session.data.load("interface-1")
    x = mesh.points[:, 0]
    np.testing.assert_allclose(mesh.point_data["eta_l"], _trough(x, 2), atol=1e-6)
    np.testing.assert_allclose(mesh.points[:, 2], WD - HU + _trough(x, 2), atol=1e-6)


def test_the_interface_is_exaggerated_with_the_free_surface(case):
    """About the still water level, as the free surface and bed: the layers keep
    their proportions."""
    session = Session()
    session.open_case(str(case))
    session.set_exaggeration("case-1", 5.0)
    session.set_time(0.0)
    mesh = session.data.load("interface-1")
    shown = session.data.display("interface-1", mesh)
    level = session.data.case_water_level("interface-1")
    assert level == pytest.approx(WD, abs=1e-3)
    np.testing.assert_allclose(
        shown.positions[:, 2], level + 5.0 * (mesh.points[:, 2] - level), atol=1e-5
    )


def test_the_two_layer_volume_is_a_volume_like_any_other(case_with_volume):
    """With the volume (P 30): a volume item, switched off as every volume, nothing
    cut from it; a slice added by hand reaches through both layers to the surface."""
    session = Session()
    session.open_case(str(case_with_volume))
    items = [session.scene.get(i) for i in session.scene.ids()]
    volumes = [item for item in items if item.kind == "volume"]
    assert len(volumes) == 1 and not volumes[0].visible
    assert not any(item.kind == "slice" for item in items)
    section = session.add_slice("y", 0.01, variable="velocity.x")
    session.set_time(1.0)
    mesh = session.data.load(section)
    u = mesh.point_data["velocity"][:, 0]
    assert u.max() == pytest.approx(0.02) and u.min() == pytest.approx(-0.005)
    assert mesh.points[:, 2].max() == pytest.approx(WD, abs=1e-3)  # up to the surface
