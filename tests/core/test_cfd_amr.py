"""CFD's adaptive mesh refinement: the refined blocks of each output (REEF3D_CFD_AMR,
3D rectilinear grids listed by an index per output) join the volume. The volume's
cells under a block are left out, a block's cells under a finer one too; slices,
iso-surfaces (the free surface, phi at 0) and the outer surface work on the whole,
and the blocks' outlines are an item of their own."""

import shutil
from pathlib import Path

import numpy as np
from reef3d_fixtures import DEPTH, eta, make_run

from lagoonviz.core import Session
from lagoonviz.core.data.amr3d import is_volume_amr, read_block

#: the blocks of every output: level 1 over four of the volume's cells (x 2-4, y 1-3,
#: z 1.5-3: around the free surface, about 2 m high), level 2 inside it
BLOCKS = [
    (1, (2.0, 4.0), (1.0, 3.0), (1.5, 3.0), (4, 4, 2)),
    (2, (2.5, 3.5), (1.5, 2.5), (1.5, 2.25), (4, 4, 2)),
]


def _ascii(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.asarray(values).ravel())


def write_block(path: Path, level, xr, yr, zr, cells, frame, finer=None):
    nx, ny, nz = cells
    x, y, z = (np.linspace(a, b, n + 1) for (a, b), n in ((xr, nx), (yr, ny), (zr, nz)))
    zc, yc, xc = np.meshgrid(
        0.5 * (z[1:] + z[:-1]), 0.5 * (y[1:] + y[:-1]), 0.5 * (x[1:] + x[:-1]), indexing="ij"
    )
    phi = DEPTH + eta(xc, yc, frame) - zc
    velocity = np.stack([np.cos(xc), 0 * xc, zc], axis=-1)
    covered = np.zeros_like(xc)
    if finer is not None:
        (fx0, fx1), (fy0, fy1), (fz0, fz1) = finer
        covered = (xc > fx0) & (xc < fx1) & (yc > fy0) & (yc < fy1) & (zc > fz0) & (zc < fz1)
    arrays = [("phi", phi, 1), ("level", np.full_like(xc, level), 1),
              ("covered", covered.astype(float), 1), ("velocity", velocity, 3)]  # fmt: skip
    body = "".join(
        f'<DataArray type="Float32" Name="{n}" NumberOfComponents="{c}" format="ascii">'
        f"{_ascii(v)}</DataArray>\n"
        for n, v, c in arrays
    )
    path.write_text(
        '<?xml version="1.0"?>\n<VTKFile type="RectilinearGrid" version="0.1" '
        'byte_order="LittleEndian">\n'
        f'<RectilinearGrid WholeExtent="0 {nx} 0 {ny} 0 {nz}">\n'
        f'<Piece Extent="0 {nx} 0 {ny} 0 {nz}">\n<CellData Scalars="phi">\n{body}</CellData>\n'
        "<Coordinates>\n"
        + "".join(
            f'<DataArray type="Float32" Name="{a}" format="ascii">{_ascii(v)}</DataArray>\n'
            for a, v in zip("xyz", (x, y, z), strict=True)
        )
        + "</Coordinates>\n</Piece>\n</RectilinearGrid>\n</VTKFile>\n"
    )


def _union(ranges):
    """The box round several boxes ((x0, x1), (y0, y1), (z0, z1)); None for none."""
    if not ranges:
        return None
    return tuple((min(r[d][0] for r in ranges), max(r[d][1] for r in ranges)) for d in range(3))


def cfd_amr_case(tmp_path, frames=3, refined=(0, 1, 2), blocks=BLOCKS, keep_free_surface=False):
    root = make_run(tmp_path / "cfd", solver="CFD", frames=frames, print_interval=0.5)
    for name in ("REEF3D_CFD_VTP_FSF", "REEF3D_CFD_VTP_BED"):
        if name.endswith("FSF") and keep_free_surface:  # as with P 180
            continue
        shutil.rmtree(root / name)
    amr = root / "REEF3D_CFD_AMR"
    amr.mkdir()
    for frame in refined:
        names = []
        for number, (level, xr, yr, zr, cells) in enumerate(blocks):
            name = f"REEF3D-CFD-AMR-{frame:08d}-{number:05d}.vtr"
            finer = _union([b[1:4] for b in blocks if b[0] == level + 1])
            write_block(amr / name, level, xr, yr, zr, cells, frame, finer)
            names.append(name)
        (amr / f"REEF3D-CFD-AMR-{frame:08d}.vtm").write_text(
            '<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet" version="1.0">\n'
            "<vtkMultiBlockDataSet>\n"
            + "".join(f'<DataSet index="{k}" file="{n}"/>\n' for k, n in enumerate(names))
            + "</vtkMultiBlockDataSet>\n</VTKFile>\n"
        )
    # a block left over from an earlier run (not in any index): not read
    shutil.copy(
        amr / "REEF3D-CFD-AMR-00000000-00001.vtr", amr / "REEF3D-CFD-AMR-00000000-00009.vtr"
    )
    return root


def test_a_block_is_read_with_its_cells(tmp_path):
    root = cfd_amr_case(tmp_path)
    assert is_volume_amr(root / "REEF3D_CFD_AMR")
    block = read_block(root / "REEF3D_CFD_AMR" / "REEF3D-CFD-AMR-00000000-00000.vtr")
    assert block.level == 1 and block.box == (2.0, 4.0, 1.0, 3.0, 1.5, 3.0)
    assert block.cells["phi"].shape == (2, 4, 4) and block.cells["velocity"].shape == (2, 4, 4, 3)
    assert block.cells["covered"].sum() == 2 * 2 * 1  # under the level 2 block


def test_the_volume_with_its_refined_blocks(tmp_path):
    root = cfd_amr_case(tmp_path)
    s = Session()
    case_id = s.open_case(root)
    case = s.data.case(case_id)
    volume = case.datasets["cfd_volume"]
    assert type(volume).__name__ == "RefinedVolume" and volume.components["level"] == 1
    assert len(volume.frames[0].pieces) == 2 + 2  # two ranks, two blocks (not the left-over)
    # the free surface: finer where the blocks are
    free = next(i for i in s.scene if i.kind == "iso_surface")
    mesh = s.data.load(free.id)
    surface = volume.read_iso(0, "phi", 0.0, ["level"])
    level = surface.point_data["level"]
    assert set(np.unique(level)) == {0.0, 1.0, 2.0}
    inner = surface.points[level == 2]
    assert np.all((inner[:, 0] >= 2.5 - 1e-6) & (inner[:, 0] <= 3.5 + 1e-6))
    expected = DEPTH + eta(inner[:, 0], inner[:, 1], 0)
    assert np.abs(inner[:, 2] - expected).max() < 0.05  # the surface where phi = 0
    assert mesh is not None and mesh.n_triangles
    # a slice through the blocks: no cell of the volume under a block
    cut = volume.read_slice(0, 1, 2.0, ["level"])
    coarse = cut.points[cut.point_data["level"] == 0]
    under = (coarse[:, 0] > 2.0 + 1e-6) & (coarse[:, 0] < 4.0 - 1e-6) & (coarse[:, 2] > 1.5 + 1e-6)
    assert not under.any()
    assert set(np.unique(cut.point_data["level"])) == {0.0, 1.0, 2.0}
    # the outer surface and its colour range by level
    outside = volume.read(1, ["velocity", "level"])
    assert outside.n_triangles and "level" in outside.point_data
    assert set(volume.sample_values(1, "level")) == {0.0, 1.0, 2.0}


def test_outputs_without_blocks_and_the_block_outlines(tmp_path):
    root = cfd_amr_case(tmp_path, frames=3, refined=(0, 1))
    s = Session()
    case_id = s.open_case(root)
    case = s.data.case(case_id)
    volume = case.datasets["cfd_volume"]
    assert len(volume.frames[2].pieces) == 2  # no index for output 2: the volume alone
    plain = volume.read_iso(2, "phi", 0.0, ["level"])
    assert set(np.unique(plain.point_data["level"])) == {0.0}
    blocks = next(i for i in s.scene if i.kind == "amr_blocks")
    assert not blocks.visible  # switched off: a tick shows them
    outlines = s.data.load(blocks.id)
    assert outlines.segments.shape == (2 * 12, 2)
    assert sorted(set(outlines.point_data["level"])) == [1.0, 2.0]
    assert case.datasets["cfd_amr_blocks"].steps == [0, 1]


def test_the_free_surface_shows_its_grid_lines(tmp_path):
    root = cfd_amr_case(tmp_path)
    s = Session()
    s.open_case(root)
    free = next(i for i in s.scene if i.kind == "iso_surface")
    assert free.properties["grid_lines"] == "off"
    # off: not made (a third of the time of each frame of a large iso-surface)
    plain = s.data.load(free.id)
    assert plain.outlines is None and plain.n_triangles
    s.set_property(free.id, "grid_lines", "dark")
    mesh = s.data.load(free.id)
    assert mesh.n_triangles == plain.n_triangles  # the same surface, now with its lines
    pairs = mesh.outlines.astype(np.int64)
    assert len(pairs) and pairs.max() < mesh.n_points  # on the surface's own points
    ends = mesh.points[pairs]
    # every line lies in a face of a cell: one coordinate the same at both ends
    same = np.isclose(ends[:, 0], ends[:, 1], atol=1e-5)
    assert same.any(axis=1).all()
    # finer inside the blocks: the level 2 block's x faces every 0.25 m
    xs = np.unique(np.round(ends[:, :, 0][same[:, 0]][:, 0], 4))
    inner = xs[(xs > 2.5) & (xs < 3.5)]
    assert {2.75, 3.0, 3.25} <= set(inner.tolist())
    shown = s.data.display(free.id, mesh)
    lines = s.data.patch_outlines(free.id, mesh, shown)
    # bug: only under the surface (it faces the rising phi: down); now on both sides
    assert lines is not None and lines.segments.shape == (2 * len(pairs), 2, 3)
    on_surface = shown.positions[pairs][:, :, 2]
    above, below = lines.segments[: len(pairs), :, 2], lines.segments[len(pairs) :, :, 2]
    assert ((above - on_surface) * (below - on_surface) <= 1e-12).all()  # either side
    assert (np.maximum(above, below) > on_surface).mean() > 0.9  # one of them above


def test_the_blocks_in_a_lagoon_store(tmp_path):
    """lagoon-convert puts the blocks into the store (an AMR set of 3D grids, as
    REEF3D does with P 18); the case opens from the store alone just the same."""
    from lagoon_format.store import Store

    from lagoonviz.core.convert import convert

    root = cfd_amr_case(tmp_path)
    s = Session()
    from_files = s.data.case(s.open_case(root)).datasets["cfd_volume"]
    expected = from_files.read_iso(1, "phi", 0.0, ["level"])
    convert(root)
    store = Store(root / "REEF3D_CFD.lagoon")
    blocks = store.amr["cfd_amr"]
    assert blocks.dims == 3 and len(blocks) == 3
    assert blocks.fields["velocity"][0] == 3 and len(blocks.grids(0)) == 2
    # the store alone: no VTU, no AMR folder
    shutil.rmtree(root / "REEF3D_CFD_VTU")
    shutil.rmtree(root / "REEF3D_CFD_AMR")
    s = Session()
    case = s.data.case(s.open_case(root))
    volume = case.datasets["cfd_volume"]
    assert type(volume).__name__ == "RefinedVolume"
    assert type(volume.blocks).__name__ == "StoreBlocks"
    got = volume.read_iso(1, "phi", 0.0, ["level"])
    assert set(np.unique(got.point_data["level"])) == {0.0, 1.0, 2.0}
    inner = got.points[got.point_data["level"] == 2]
    assert len(inner) == (expected.point_data["level"] == 2).sum()
    outlines = s.data.load(next(i.id for i in s.scene if i.kind == "amr_blocks"))
    assert outlines.segments.shape == (24, 2)
    # the blocks' own times from the store (REEF3D writes the volume after them: its
    # times lag one output, and the timeline must not fall back to P 30 x output)
    own = case.datasets["cfd_amr_blocks"]
    np.testing.assert_allclose(own.times, blocks.times)
    stored = zip(blocks.steps.tolist(), blocks.times.tolist(), strict=True)
    assert volume.blocks.times == dict(stored)


#: the level 1 block of two ranks, side by side at x = 3, and each rank's level 0
#: round them, as REEF3D writes them (G 40): the volume's own cells, overlapping
SPLIT = [
    (0, (1.0, 3.0), (0.0, 4.0), (0.0, 3.0), (2, 4, 2)),
    (0, (2.0, 5.0), (0.0, 4.0), (0.0, 3.0), (3, 4, 2)),
    (1, (2.0, 3.0), (1.0, 3.0), (1.5, 3.0), (2, 4, 2)),
    (1, (3.0, 4.0), (1.0, 3.0), (1.5, 3.0), (2, 4, 2)),
    (2, (2.5, 3.5), (1.5, 2.5), (1.5, 2.25), (4, 4, 2)),
]


def _open_edges(mesh) -> np.ndarray:
    """The edges of a surface that only one triangle has: (n, 2, 3)."""
    points = np.round(mesh.points.astype(np.float64), 5)
    _, ids = np.unique(points, axis=0, return_inverse=True)
    ids = ids.ravel()
    t = mesh.triangles.astype(np.int64)
    edges = np.sort(ids[np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])], axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    first = np.zeros(ids.max() + 1, np.int64)
    first[ids] = np.arange(len(ids))
    return mesh.points[first[unique[count == 1]]].astype(np.float64)


def _widest_crack(edges: np.ndarray, inside) -> float:
    """How far the middle of an open edge inside lies from every other open edge: 0
    where the other side of a seam lies on it (a T-junction of a finer block)."""
    middles = edges.mean(axis=1)
    worst = 0.0
    for e in np.flatnonzero(inside(middles)):
        a, b = np.delete(edges[:, 0], e, axis=0), np.delete(edges[:, 1], e, axis=0)
        ab = b - a
        t = np.clip(((middles[e] - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0, 1)
        worst = max(worst, float(np.linalg.norm(a + t[:, None] * ab - middles[e], axis=1).min()))
    return worst


def _loose_ends(segments: np.ndarray, inside) -> float:
    """How far each end of a contour line inside lies from the next line's end: 0
    where the lines go on across the faces of the blocks."""
    ends = segments.reshape(-1, 3).astype(np.float64)
    worst = 0.0
    for n in np.flatnonzero(inside(ends)):
        d = np.linalg.norm(ends - ends[n], axis=1)
        d[n] = np.inf
        d[n ^ 1] = np.inf  # the other end of its own segment
        worst = max(worst, float(d.min()))
    return worst


def _in_plan(p):
    return (p[:, 0] > 0.01) & (p[:, 0] < 7.99) & (p[:, 1] > 0.01) & (p[:, 1] < 3.99)


def _in_cut(p):
    return (p[:, 0] > 0.01) & (p[:, 0] < 7.99) & (p[:, 2] > 0.01) & (p[:, 2] < 2.99)


def test_the_blocks_meet_without_a_crack(tmp_path):
    """Bug: each block carried its cells on to its faces, so it and the cells next
    to it (the volume, a coarser block, the block of the next rank) disagreed
    there: the free surface had a crack along the faces of the blocks and contour
    lines on a slice a gap. Now a face takes the values of the coarser cells as
    their cut has them, and a face between two ranks the mean of both. Each rank's
    level 0 round the blocks is the volume's own: left out."""
    from lagoonviz.core.contours import contour_segments

    root = cfd_amr_case(tmp_path, blocks=SPLIT)
    s = Session()
    volume = s.data.case(s.open_case(root)).datasets["cfd_volume"]
    assert len(volume.frames[0].pieces) == 2 + 3  # the volume's two ranks, levels 1 and 2
    for index in (0, 1):
        surface = volume.read_iso(index, "phi", 0.0, ["level"])
        assert set(np.unique(surface.point_data["level"])) == {0.0, 1.0, 2.0}
        assert _widest_crack(_open_edges(surface), _in_plan) < 1e-5
        for y in (1.9, 2.6):
            cut = volume.read_slice(index, 1, y, ["phi", "velocity"])
            # (a component: linear across the cells; the length of a vector is not,
            # its lines meet the finer cells' extra nodes only nearly)
            for name in ("phi", "velocity.x", "velocity.z"):
                values = cut.scalar(name)
                levels = list(np.linspace(values.min(), values.max(), 12)[1:-1])
                lines = contour_segments(cut.points, cut.triangles, values, levels)
                assert len(lines) and _loose_ends(lines, _in_cut) < 1e-5, (index, y, name)


#: a level 1 block across the whole width (y 0-4, both side walls), level 2 in it
ACROSS = [
    (1, (2.0, 4.0), (0.0, 4.0), (1.5, 3.0), (4, 8, 2)),
    (2, (2.5, 3.5), (1.5, 2.5), (1.5, 2.25), (4, 4, 2)),
]


def _area(points, triangles, axis) -> float:
    t = points[triangles.astype(np.int64)].astype(np.float64)
    return 0.5 * float(np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, axis]).sum())


def test_the_outer_surface_is_the_domain_s_sides_alone(tmp_path):
    """Bug: the faces of a block and of the volume's cells round it do not match (a
    coarse face against four fine ones), so they stayed in the outer surface: the
    walls of every block and of the hole round it, inside the volume. Where a block
    reached a side of the domain they met the side's faces at the block's edge,
    whose shading went round with them: the side looked sunk in where the mesh was
    refined, and a see-through or cut volume showed the boxes inside. Now the outer
    surface is the domain's sides, each whole."""
    root = cfd_amr_case(tmp_path, blocks=ACROSS)
    s = Session()
    volume = s.data.case(s.open_case(root)).datasets["cfd_volume"]
    for index in (0, 2):
        outside = volume.read(index, ["phi", "level"])
        p = outside.points.astype(np.float64)
        low, high = p.min(axis=0), p.max(axis=0)
        corners = p[outside.triangles.astype(np.int64)]
        on_side = np.zeros(len(corners), bool)
        for d in range(3):
            for side in (low[d], high[d]):
                on_side |= (np.abs(corners[:, :, d] - side) < 1e-6).all(axis=1)
        assert on_side.all()
        size = high - low
        for d in range(3):  # each side once, without a hole or a face twice
            other = [size[e] for e in range(3) if e != d]
            assert np.isclose(_area(p, outside.triangles, d), 2 * other[0] * other[1])
        # the block's own cells on the side walls it reaches (y = 0 and 4)
        wall = p[np.abs(p[:, 1] - low[1]) < 1e-6]
        assert np.isclose(wall[:, 0], 2.5).any()  # a fine node: the coarse are 1 m apart
        assert (outside.point_data["level"] == 1).any()


def test_a_refinement_that_stays_is_planned_once(tmp_path, monkeypatch):
    """Blocks in the same places from output to output (their files are each
    output's own): the outer surface's faces and a slice's cuts are found once,
    not for every frame; blocks that move are planned anew."""
    from lagoonviz.core.data import mesh, reef3d_dataset

    root = cfd_amr_case(tmp_path)
    volume = Session().data.open(root).datasets["cfd_volume"]
    assert volume._layout(0) == volume._layout(1) == volume._layout(2)
    built, cut = [], []
    build, plan_cut = mesh.VolumePlan.build, reef3d_dataset.plan_cut
    monkeypatch.setattr(
        mesh.VolumePlan, "build", staticmethod(lambda pieces: built.append(1) or build(pieces))
    )
    monkeypatch.setattr(reef3d_dataset, "plan_cut", lambda *a: cut.append(1) or plan_cut(*a))
    outside = [volume.read(frame, ["velocity"]) for frame in (0, 1, 2)]
    assert len(built) == 1 and outside[1].triangles is outside[0].triangles
    slices = [volume.read_slice(frame, 1, 2.0, ["level"]) for frame in (0, 1, 2, 0)]
    assert len(cut) == len(volume.frames[0].pieces)  # each piece once
    assert slices[3].n_points == slices[0].n_points
    # a block moved in output 1: another layout, its own plans (and not the others')
    moved = [BLOCKS[0], (2, (3.0, 4.0), (1.5, 2.5), (1.5, 2.25), (4, 4, 2))]
    other = cfd_amr_case(tmp_path / "moved")
    amr = other / "REEF3D_CFD_AMR"
    level, xr, yr, zr, cells = moved[1]
    write_block(amr / "REEF3D-CFD-AMR-00000001-00001.vtr", level, xr, yr, zr, cells, 1)
    write_block(amr / "REEF3D-CFD-AMR-00000001-00000.vtr", *BLOCKS[0], 1, (xr, yr, zr))
    volume = Session().data.open(other).datasets["cfd_volume"]
    assert volume._layout(0) == volume._layout(2) != volume._layout(1)
    built.clear()
    surfaces = [volume.read(frame, ["level"]) for frame in (0, 1, 2)]
    assert len(built) == 2 and surfaces[2].triangles is surfaces[0].triangles
    cuts = [volume.read_slice(frame, 1, 2.0, ["level"]) for frame in (0, 1, 2)]
    inner = [c.points[c.point_data["level"] == 2][:, 0] for c in cuts]
    assert inner[0].min() < 2.6 and inner[1].min() > 2.99 and inner[2].min() < 2.6


def test_the_blocks_are_cut_as_one(tmp_path, monkeypatch):
    """The blocks an iso-surface passes through are cut together (a thousand
    blocks were a thousand cuts), those it does not pass through not at all: the
    same points with the same values, the same triangles in another order."""
    from lagoonviz.core.data.amr3d import RefinedVolume
    from lagoonviz.core.data.reef3d import Dataset

    root = cfd_amr_case(tmp_path)
    volume = Session().data.open(root).datasets["cfd_volume"]

    def by_rows(triangles):
        return triangles[np.lexsort(triangles.T[::-1])]

    for options in ({}, {"water_side": True}, {"grid_lines": True}):
        names = ["velocity", "level"]
        together = volume.read_iso(1, "phi", 0.0, names, **{"grid_lines": False, **options})
        with monkeypatch.context() as each:  # every block on its own, as before
            each.setattr(RefinedVolume, "_cuts_together", Dataset._cuts_together)
            alone = volume.read_iso(1, "phi", 0.0, names, **{"grid_lines": False, **options})
        np.testing.assert_array_equal(together.points, alone.points)
        for name in alone.point_data:
            np.testing.assert_array_equal(together.point_data[name], alone.point_data[name])
        np.testing.assert_array_equal(by_rows(together.triangles), by_rows(alone.triangles))
        np.testing.assert_allclose(together.normals, alone.normals, atol=1e-6)
        if options.get("grid_lines"):
            np.testing.assert_array_equal(by_rows(together.outlines), by_rows(alone.outlines))
    # a level no block reaches (phi = 2: a metre under the blocks): none made
    made = []
    piece = RefinedVolume._piece
    monkeypatch.setattr(
        RefinedVolume,
        "_piece",
        lambda self, path, *a, **k: made.append(path) or piece(self, path, *a, **k),
    )
    deep = volume.read_iso(1, "phi", 1.9, ["level"], grid_lines=False)
    assert deep.n_triangles and set(np.unique(deep.point_data["level"])) == {0.0}
    assert not [path for path in made if path in volume._block_keys]


def test_cells_under_blocks_and_seams_per_array(tmp_path):
    """The volume's cells under the blocks are found from the cells near them (as
    asking every cell for every block finds them), and a block's node values are
    worked out once per frame and array, whichever arrays are asked for together."""
    from lagoonviz.core.data import amr3d

    root = cfd_amr_case(tmp_path)
    volume = Session().data.open(root).datasets["cfd_volume"]
    piece = volume.base._piece(volume.base.frames[0].pieces[0], point_arrays=[])
    boxes = [volume.blocks.box(key) for key in volume.amr_blocks(0)]
    kept = amr3d._without_covered(piece, boxes)
    cells = piece.connectivity.reshape(-1, 8)
    centres = piece.points[cells].mean(axis=1)
    inside = np.zeros(len(cells), bool)
    for x0, x1, y0, y1, z0, z1 in boxes:
        inside |= (
            (centres[:, 0] > x0) & (centres[:, 0] < x1) & (centres[:, 1] > y0)
            & (centres[:, 1] < y1) & (centres[:, 2] > z0) & (centres[:, 2] < z1)
        )  # fmt: skip
    assert inside.any() and not inside.all()
    np.testing.assert_array_equal(kept.connectivity, cells[~inside].ravel())
    assert amr3d._without_covered(piece, []) is piece
    made = []
    seamless = amr3d.seamless_nodes

    def amr3d_seamless(blocks, names, lattice=None):
        made.append(list(names))
        return seamless(blocks, names, lattice)

    try:
        amr3d.seamless_nodes = amr3d_seamless
        both = volume._seamless(1, ["phi", "velocity"])
        one = volume._seamless(1, ["velocity"])
        more = volume._seamless(1, ["velocity", "phi", "level"])
    finally:
        amr3d.seamless_nodes = seamless
    assert made == [["phi", "velocity"]]
    block = volume.amr_blocks(1)[0]
    assert one[block]["velocity"] is both[block]["velocity"] is more[block]["velocity"]
    assert set(one[block]) == {"velocity"} and set(more[block]) == {"phi", "velocity"}


def test_with_refinement_the_free_surface_is_the_refined_one(tmp_path):
    """A CFD run with mesh refinement that also writes its free surface (P 180): that
    surface is the level set's zero on level 0 alone, so the free surface shown is the
    iso-surface of the refined volume (finer where the blocks are); the P 180 surface
    is there, switched off. The same from the LAGOON store."""
    from lagoonviz.core.convert import convert

    root = cfd_amr_case(tmp_path, keep_free_surface=True)
    for opened in (root, "store"):
        if opened == "store":
            convert(root)
            shutil.rmtree(root / "REEF3D_CFD_VTU")
            shutil.rmtree(root / "REEF3D_CFD_AMR")
            shutil.rmtree(root / "REEF3D_CFD_VTP_FSF")
        s = Session()
        s.open_case(root)
        items = {i.name: i for i in s.scene}
        free = items["Free surface"]
        assert free.kind == "iso_surface" and free.visible
        assert free.properties["iso_by"] == "phi"
        level0 = items["Free surface (level 0)"]
        assert level0.kind == "free_surface" and not level0.visible
        mesh = s.data.load(free.id)
        s.set_property(free.id, "variable", "level")
        levels = s.data.load(free.id).point_data["level"]
        assert mesh.n_points and set(np.unique(levels)) == {0.0, 1.0, 2.0}


def test_without_refinement_the_written_free_surface_is_shown(tmp_path):
    root = make_run(tmp_path / "cfd", solver="CFD", frames=2, print_interval=0.5)
    s = Session()
    s.open_case(root)
    kinds = [(i.kind, i.visible) for i in s.scene]
    assert ("free_surface", True) in kinds and not any(k == "iso_surface" for k, _ in kinds)
