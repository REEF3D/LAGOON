"""What REEF3D's stores hold since format 0.6: a tank that is shaken or tilted
(B 181 - B 183, B 192: the grid at rest and a motion per output), SEASTATE's maps in
its own store, and maps of a run's cells: SFLOW's maxima (P 112) on all blocks of a
multi-block grid and NHFLOW's tidal statistics (P 160)."""

import numpy as np
import pytest
from lagoon_format.amr import AmrGrid
from lagoon_format.store import Store, StoreError, StoreWriter

from lagoonviz.core import Session
from lagoonviz.core.data.lagoon import store_datasets
from lagoonviz.core.data.reef3d import open_case

X, Y, Z = np.linspace(0.0, 1.0, 6), np.linspace(0.0, 0.2, 3), np.linspace(0.0, 0.5, 5)
#: per output: the angle [rad] from x towards z about (0.5, 0), and the shift in x
MOTIONS = ((0.0, 0.0), (0.1, 0.02), (-0.05, 0.0))


def place(points, t):
    """REEF3D's vtu3D::structureWrite: the turn about x = 0.5, z = 0 and the shift."""
    angle, shift = MOTIONS[t]
    x, y, z = (np.asarray(points, np.float64)[..., k] for k in range(3))
    turned = (x - 0.5) * np.cos(angle) - z * np.sin(angle) + 0.5 + shift
    return np.stack([turned, y, (x - 0.5) * np.sin(angle) + z * np.cos(angle)], axis=-1)


@pytest.fixture
def tank(tmp_path):
    writer = StoreWriter.create(tmp_path / "REEF3D_CFD.lagoon", solver="CFD")
    volume = writer.add_output(
        *("volume", "cartesian", X, Y, {"phi": 1, "velocity": 3}),
        [((0, 0, 0), (6, 3, 5))],
        z=Z,
        moving=True,
    )
    shape = (5, 3, 6)
    level = np.broadcast_to(0.26 - Z[:, None, None], shape)  # still water in the tank
    velocity = np.zeros((*shape, 3))
    velocity[..., 0] = 1.0
    for t, (angle, shift) in enumerate(MOTIONS):
        c = (0.5 - 0.5 * np.cos(angle) + shift, 0.0, -0.5 * np.sin(angle))
        q = (np.cos(angle / 2), 0.0, -np.sin(angle / 2), 0.0)
        volume.append(0.1 * t, t, [{"phi": level, "velocity": velocity}], motion=(c, q))
    writer.close()
    return tmp_path / "REEF3D_CFD.lagoon"


def test_a_motion_per_output(tank):
    output = Store(tank)["volume"]
    assert output.moving and output.info["motion"] == "rigid"
    for t in range(3):
        matrix, shift = output.motion(t)
        x = np.array([[1.0, 0.2, 0.5], [0.0, 0.0, 0.0]])
        np.testing.assert_allclose(x @ matrix.T + shift, place(x, t), atol=1e-12)


def test_a_motion_belongs_to_a_moving_grid(tmp_path):
    writer = StoreWriter.create(tmp_path / "still.lagoon", solver="CFD")
    still = writer.add_output("volume", "cartesian", X, Y, {}, [((0, 0, 0), (6, 3, 5))], z=Z)
    with pytest.raises(StoreError, match="motion"):
        still.append(0.0, 0, [{}], motion=((0, 0, 0), (1, 0, 0, 0)))
    assert not still.output.moving
    matrix, shift = still.output.motion(0)
    assert np.array_equal(matrix, np.eye(3)) and not shift.any()


@pytest.mark.parametrize("t", [0, 1, 2])
def test_the_tank_drawn_where_it_is(tank, t):
    volume = store_datasets(tank)[0]
    faces, rest = volume.read(t, ["phi"]), volume.at_rest.read(t, ["phi"])
    np.testing.assert_allclose(faces.points, place(rest.points, t), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(faces.normals, axis=1), 1.0, atol=1e-5)
    piece = volume._piece(volume.frames[t].pieces[0], ["phi"])
    grid = np.stack(np.meshgrid(Z, Y, X, indexing="ij")[::-1], axis=-1).reshape(-1, 3)
    np.testing.assert_allclose(piece.points, place(grid, t), atol=1e-6)
    # the water surface turns with the tank: flat in it, a slope in the room
    free = volume.read_iso(t, "phi", 0.0)
    angle, shift = MOTIONS[t]
    x = np.linspace(0.05, 0.95, 5)
    line = place(np.stack([x, 0 * x, 0 * x + 0.26], axis=-1), t)
    order = np.argsort(free.points[:, 0])
    np.testing.assert_allclose(
        np.interp(line[:, 0], free.points[order, 0], free.points[order, 2]), line[:, 2], atol=1e-5
    )
    # a cut stays where it is asked for while the tank moves through it
    cut = volume.read_slice(t, 0, 0.5, ["phi"])
    np.testing.assert_allclose(cut.points[:, 0], 0.5, atol=1e-6)
    lines = volume.read_streamlines(t, "velocity", 0, 0.5, 5)
    assert lines.n_points
    slope = np.polyfit(lines.points[:, 0], lines.points[:, 2], 1)[0] if t == 0 else None
    assert slope is None or abs(slope) < 1e-6


def test_the_floor_moves_with_the_tank(tank):
    case = open_case(tank.parent)
    bed = next(d for d in case.datasets.values() if d.role == "bed")
    assert len(bed) == 3
    floor = bed.read(1)
    assert floor.n_triangles == 2 * 5 * 2
    corner = place([1.0, 0.0, 0.0], 1)
    assert np.linalg.norm(floor.points - corner, axis=1).min() < 1e-6


def test_seastate_store_shows_the_sea_state(tmp_path):
    """REEF3D's store of SEASTATE: the map with the vectors made from its scalars."""
    writer = StoreWriter.create(tmp_path / "REEF3D_SEASTATE.lagoon", solver="SEASTATE")
    x, y = np.arange(7.0) * 100, np.arange(5.0) * 100
    names = ("Hs", "Tm01", "Tm-10", "Tp", "dir", "spread", "depth", "wet")
    out = writer.add_output(
        "seastate", "surface", x, y, dict.fromkeys(names, 1), [((0, 0), (7, 5))]
    )
    wet = np.ones((5, 7))
    wet[:, 6] = 0.0
    for t in range(2):
        data = {name: np.full((5, 7), 1.0 + t) for name in names}
        data |= {"z": np.full((5, 7), 12.0), "dir": np.full((5, 7), 90.0), "wet": wet}
        out.append(60.0 * t, t, [data])
    writer.close()
    s = Session()
    s.open_case(tmp_path)
    item = next(i for i in s.scene if i.kind == "seastate")
    assert item.properties["variable"] == "Hs"
    assert item.properties["vectors_of"] == "wave_direction"
    dataset = s.data.dataset(item.id)
    assert dataset.key == "seastate_seastate" and dataset.role == "seastate"
    s.set_time(1)
    mesh = s.data.load(item.id)
    np.testing.assert_allclose(mesh.points[:, 2], 12.0)
    np.testing.assert_allclose(mesh.point_data["wave_direction"][0], (0, 1, 0), atol=1e-6)
    shown = s.data.display(item.id, mesh)
    assert mesh.points[np.unique(shown.triangles), 0].max() < 600.0  # dry land left out
    assert dataset.read(1).point_data["wave_vector"][0, 1] == pytest.approx(2.0)


NAN = np.nan


def maxima(tmp_path):
    """Two blocks beside each other, curvilinear: 4 x 2 and 2 x 2 cells of 10 m; the
    last column of block 0 is its ring (block 1 has those cells)."""
    writer = StoreWriter.create(tmp_path / "REEF3D_SFLOW.lagoon", solver="SFLOW")
    x, y = np.arange(5.0) * 10, np.arange(3.0) * 10
    out = writer.add_output("free_surface", "surface", x, y, {"eta": 1}, [((0, 0), (5, 3))])
    out.append(0.0, 0, [{"z": np.ones((3, 5)), "eta": np.zeros((3, 5))}])
    fields = {n: (1, "float32") for n in ("max_eta", "inundation", "bed", "elevation")}
    create = {
        "fields": {**fields, "covered": (1, "int32")},
        "attributes": {"dataset": "sflow_maxima", "role": "maxima"},
        "curvilinear": True,
    }
    amr = writer.amr_writer("sflow_maxima", create)

    def grid(i0, i1, eta, covered):
        gx, gy = np.meshgrid(np.arange(i0, i1 + 1) * 10.0, np.arange(3) * 10.0)
        eta = np.array(eta, np.float64)
        bed = np.full(eta.shape, 0.9)
        data = {"max_eta": eta, "inundation": np.where(np.isnan(eta), 0.0, 2.0), "bed": bed}
        data |= {"elevation": np.where(np.isnan(eta), bed, eta + 1.0)}
        return AmrGrid(0, gx, gy, {**data, "covered": np.array(covered)})

    ring = [[0, 0, 0, 2], [0, 0, 0, 2]]
    amr.append(
        *(100.0, 0),
        [
            grid(0, 4, [[0.1, 0.2, NAN, NAN], [0.3, NAN, 0.4, NAN]], ring),
            grid(3, 5, [[0.5, 0.6], [NAN, 0.7]], [[0, 0], [0, 0]]),
        ],
    )
    writer.close()
    return tmp_path


def test_a_case_with_maxima_keeps_its_name(tmp_path):
    s = Session()
    s.open_case(maxima(tmp_path))
    assert next(i for i in s.scene if i.kind == "case").name == tmp_path.name


def test_maxima_cell_by_cell_on_all_blocks(tmp_path):
    case = open_case(maxima(tmp_path))
    found = case.datasets["sflow_maxima"]
    assert found.role == "maxima" and found.default_variable() == "max_eta"
    assert "covered" not in found.components
    mesh = found.read(0, ["max_eta"])
    assert mesh.n_triangles == 2 * (6 + 4)  # the ring's two cells are block 1's
    values = mesh.point_data["max_eta"].reshape(-1, 4)
    assert np.array_equal(values[:, :1].repeat(4, axis=1), values, equal_nan=True)
    np.testing.assert_allclose(
        values[:, 0], [0.1, 0.2, NAN, 0.3, NAN, 0.4, 0.5, 0.6, NAN, 0.7], atol=1e-6
    )
    # block 0's nodes on its ring (x = 30 m) at the height of the cells shown there, not
    # of the ring's own (no level in it: the bed)
    ring = mesh.points[:, 0] == 30.0
    assert mesh.points[ring, 2].min() == pytest.approx(0.9)  # beside a cell never wet
    corner = mesh.points.reshape(-1, 4, 3)[5, 2]  # of the cell of 0.4 m: its corner on both
    np.testing.assert_allclose(corner, (30.0, 20.0, 1.4), atol=1e-6)
    # the free surface is still the case's, not the maxima
    assert case.main_datasets()["free_surface"].key == "sflow_free_surface"
    assert "amr" not in case.main_datasets() and [d.key for d in case.run_maps()] == [found.key]


def test_maxima_in_the_scene(tmp_path):
    s = Session()
    s.open_case(maxima(tmp_path))
    item = next(i for i in s.scene if i.name == "Maxima of the run")
    assert item.kind == "seastate" and not item.visible
    assert item.properties["variable"] == "max_eta"
    mesh = s.data.load(item.id)
    shown = s.data.display(item.id, mesh)
    assert len(shown.triangles) == 2 * 7  # cells never wet left out


def test_tidal_statistics(tmp_path):
    writer = StoreWriter.create(tmp_path / "REEF3D_NHFLOW.lagoon", solver="NHFLOW")
    fields = ("eta_mean", "wet_fraction", "elevation", "M2_eta_amp")
    create = {
        "fields": dict.fromkeys(fields, (1, "float32")),
        "attributes": {"dataset": "nhflow_tidal", "role": "tidal"},
    }
    amr = writer.amr_writer("nhflow_tidal", create)
    x, y = np.arange(4.0), np.arange(3.0)
    for t in range(2):
        data = {n: np.full((2, 3), 1.0) for n in fields}
        data["M2_eta_amp"][:] = NAN if t == 0 else 0.8  # the record too short at first
        data["wet_fraction"][0, 0] = 0.0
        amr.append(86400.0 * (t + 1), t, [AmrGrid(0, x, y, data)])
    writer.close()
    dataset = store_datasets(tmp_path / "REEF3D_NHFLOW.lagoon")[0]
    assert dataset.role == "tidal" and dataset.default_variable() == "M2_eta_amp"
    assert np.isnan(dataset.read(0, ["M2_eta_amp"]).point_data["M2_eta_amp"]).all()
    mesh = dataset.read(1, ["M2_eta_amp"])
    np.testing.assert_allclose(mesh.point_data["M2_eta_amp"], 0.8, rtol=1e-6)
    assert mesh.point_data["wet"].sum() == 4 * 5
