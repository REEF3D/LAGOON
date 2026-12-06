# Architect: Hans Bihs
"""A 2D case shown as wide as the 3D cases beside it (a runtime-coupled FNPF-CFD
run: FNPF in 2D over the whole flume, CFD in 3D over part of it): its output, a
strip one cell wide and the same at every y, stretched across y; own or given."""

import numpy as np
from reef3d_fixtures import make_run, write_parallel, write_piece

from lagoonviz.core import Session
from lagoonviz.core.data.manager import WIDTH_2D


def _fnpf_2d(root, frames=2):
    """A 2D FNPF run: control.txt B 2 nx 1 nz, B 10 y -0.025 - 0.025; its free surface
    two rows of points, x 0 - 8."""
    root.mkdir(parents=True)
    (root / "control.txt").write_text("B 1 0.05\nB 2 8 1 10\nB 10 0.0 8.0 -0.025 0.025 0.0 4.0\n")
    (root / "ctrl.txt").write_text("A 10 3\nP 30 0.5\nP 180 1\n")
    folder = root / "REEF3D_FNPF_VTP_FSF"
    folder.mkdir()
    xs = np.arange(9.0)
    x, y = np.meshgrid(xs, [-0.025, 0.025], indexing="ij")
    x, y = x.ravel(), y.ravel()
    quads = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(8)]
    tris = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    for frame in range(frames):
        e = (0.1 * np.sin(x - 0.5 * frame)).astype(np.float32)
        points = np.stack([x, y, 2.0 + e], axis=1).astype(np.float32)
        name = f"REEF3D-FNPF-FSF-{frame:08d}-000001.vtp"
        write_piece(
            folder / name,
            "PolyData",
            points,
            {"eta": e},
            tris.ravel(),
            np.arange(3, 3 * len(tris) + 1, 3),
        )
        write_parallel(folder / f"REEF3D-FNPF-FSF-{frame:08d}.pvtp", "PolyData", [name], {"eta": 1})
    return root


def _surface(session, case_id):
    return next(
        i.id for i in session.scene if i.kind == "free_surface" and i.properties["case"] == case_id
    )


def test_a_2d_case_as_wide_as_the_3d_one(tmp_path):
    s = Session()
    fnpf = s.open_case(_fnpf_2d(tmp_path / "fnpf"))
    item = _surface(s, fnpf)
    data = s.data
    assert data.two_d_case(fnpf)
    # alone: nothing wider, its own strip
    assert data.case_widening(fnpf) is None
    assert np.ptp(data.load(item).points[:, 1]) < 0.06
    # beside a 3D case (y 0 - 4): stretched across its width, the same values
    cfd_run = make_run(tmp_path / "cfd", solver="CFD", frames=2, volume=False)
    (cfd_run / "control.txt").write_text("B 1 1.0\nB 2 2 4 4\nB 10 3.0 5.0 0.0 4.0 0.0 4.0\n")
    cfd = s.open_case(cfd_run)
    assert not data.two_d_case(cfd)
    assert data.case_widening(fnpf) == (-0.025, 0.025, 0.0, 4.0, 3.0, 5.0)
    mesh = data.load(item)
    # not under the 3D case (x 3 - 5): its free surface shows there
    middle = mesh.points[mesh.triangles.astype(int)][..., 0].mean(axis=1)
    assert len(middle) == 12 and not ((middle > 3.0) & (middle < 5.0)).any()
    s.set_property(fnpf, "width_2d_gap", False)
    mesh = data.load(item)
    assert mesh.n_triangles == 16
    np.testing.assert_allclose(
        [mesh.points[:, 1].min(), mesh.points[:, 1].max()], [0, 4], atol=1e-6
    )
    np.testing.assert_allclose(mesh.points[:, 2], 2.0 + mesh.point_data["eta"], atol=1e-6)
    normals = data.display(item, mesh).normals
    assert np.abs(normals[:, 1]).max() < 1e-6  # (the same along y: no tilt)
    # the 3D case is not changed
    assert data.case_widening(cfd) is None
    # own: the strip again; given: that range
    s.set_property(fnpf, "width_2d", WIDTH_2D[1])
    assert np.ptp(data.load(item).points[:, 1]) < 0.06
    s.set_properties(fnpf, width_2d=WIDTH_2D[2], width_2d_from=-1.0, width_2d_to=1.0)
    assert np.isclose(data.load(item).points[:, 1].min(), -1.0)
    assert np.isclose(data.load(item).points[:, 1].max(), 1.0)
