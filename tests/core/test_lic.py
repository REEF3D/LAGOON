# LAGOON — the flow as a texture of streaks (line integral convolution)
# Architect: Hans Bihs
"""LIC (core.lic): the points and the flow put on a grid of pixels, noise smeared
along the flow, the texture laid over the item: a surface in the x-y plane, a slice
in its plane; flowing streaks move with the time; in Blender a textured mesh."""

import json

import numpy as np
from reef3d_fixtures import make_run

from lagoonviz.core import Session, lic


def _square(n=41, size=10.0):
    """A square of points on a grid, triangulated, in the x-y plane."""
    x, y = np.meshgrid(np.linspace(0, size, n), np.linspace(0, size, n))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
    return points, np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])


def test_a_linear_field_is_put_on_the_grid_as_it_is():
    points, triangles = _square()
    values = np.c_[points[:, 0] + 2 * points[:, 1], points[:, 0]]
    grid, mask = lic.rasterize(
        points[:, 0], points[:, 1], triangles, values, (0, 10, 0, 10), (50, 25)
    )
    assert grid.shape == (25, 50, 2) and mask.all()
    # pixel centres at (i + 0.5) / 50 * 10, (j + 0.5) / 25 * 10
    xs = (np.arange(50) + 0.5) / 50 * 10
    ys = (np.arange(25) + 0.5) / 25 * 10
    np.testing.assert_allclose(grid[..., 0], xs[None, :] + 2 * ys[:, None], atol=1e-9)
    # a mesh finer than the pixels (most triangles hold no pixel centre): all filled
    fine, fine_triangles = _square(201)
    _, covered = lic.rasterize(
        fine[:, 0], fine[:, 1], fine_triangles, fine[:, :2], (0, 10, 0, 10), (40, 40)
    )
    assert covered.all()
    # a hole (no triangles over the right half): transparent there
    left = triangles[points[triangles][:, :, 0].max(axis=1) <= 5.0]
    _, mask = lic.rasterize(points[:, 0], points[:, 1], left, values, (0, 10, 0, 10), (50, 25))
    assert mask[:, :24].all() and not mask[:, 26:].any()


def test_the_streaks_follow_the_flow():
    """A flow along x: the texture changes little along x, much across it; turned,
    the other way round."""
    shape = (120, 160)
    mask = np.ones(shape, bool)
    along_x = np.zeros((*shape, 2))
    along_x[..., 0] = 1.0
    texture = lic.lic(along_x, mask, length=20)
    assert texture.shape == shape and 0.0 <= texture.min() and texture.max() <= 1.0
    inner = texture[10:-10, 30:-30]
    change_x = np.abs(np.diff(inner, axis=1)).mean()
    change_y = np.abs(np.diff(inner, axis=0)).mean()
    assert change_x < 0.4 * change_y
    along_y = np.zeros((*shape, 2))
    along_y[..., 1] = 1.0
    turned = lic.lic(along_y, mask, length=20)[30:-30, 10:-10]
    assert np.abs(np.diff(turned, axis=0)).mean() < 0.4 * np.abs(np.diff(turned, axis=1)).mean()
    # flowing streaks: another phase, another texture; the same phase, the same
    assert not np.allclose(
        lic.lic(along_x, mask, 20, phase=0.0), lic.lic(along_x, mask, 20, phase=1.0)
    )
    np.testing.assert_array_equal(
        lic.lic(along_x, mask, 20, phase=1.0), lic.lic(along_x, mask, 20, phase=1.0)
    )


def test_the_overlay_darkens_and_lightens_and_is_clear_outside():
    streaks = np.array([[0.0, 0.5, 1.0, 0.2]])
    mask = np.array([[True, True, True, False]])
    image = lic.overlay(streaks, mask, strength=1.0)
    assert image.shape == (1, 4, 4) and image.dtype == np.uint8
    assert tuple(image[0, 0]) == (0, 0, 0, 255)  # dark streak: black
    assert image[0, 1, 3] == 0  # grey: nothing over the item's colour
    assert tuple(image[0, 2, :3]) == (255, 255, 255) and 0 < image[0, 2, 3] < 255
    assert image[0, 3, 3] == 0  # outside: clear
    assert lic.overlay(streaks, mask, 0.0)[..., 3].max() == 0


def test_the_texture_of_a_vortex(tmp_path):
    points, triangles = _square(61, 20.0)
    dx, dy = points[:, 0] - 10.0, points[:, 1] - 10.0
    flow = np.c_[-dy, dx, np.zeros(len(points))]
    made = lic.make("item", points, triangles, flow, (0, 1), resolution=200)
    assert made.image.shape == (200, 200, 4) and made.texcoords.shape == (len(points), 2)
    assert made.texcoords.min() == 0.0 and made.texcoords.max() == 1.0
    assert lic.make("item", points, triangles, 0 * flow[:-1], (0, 1)) is None  # no flow


def _run(tmp_path, solver="NHFLOW"):
    return make_run(tmp_path / solver, solver=solver, frames=4, print_interval=0.5)


def test_an_item_draws_its_flow_texture(tmp_path):
    """The free surface: in the x-y plane, lifted over it; a slice: in its plane, on
    both sides; in 2D a vertical slice has none; flowing streaks follow the time."""
    session = Session()
    session.open_case(_run(tmp_path))
    data = session.data
    surface = next(i for i in session.scene if i.kind == "free_surface")
    assert data.load(surface.id) is not None
    assert (
        data.lic_texture(
            surface.id, data.load(surface.id), data.display(surface.id, data.load(surface.id))
        )
        is None
    )
    session.set_property(surface.id, "lic_of", "velocity")
    session.set_property(surface.id, "lic_size", 300)
    assert "velocity" in data.frame_key(surface.id).arrays
    mesh = data.load(surface.id)
    shown = data.display(surface.id, mesh)
    texture = data.lic_texture(surface.id, mesh, shown)
    assert texture is not None and max(texture.image.shape[:2]) == 300
    assert (texture.positions[:, 2] > shown.positions[:, 2]).all()  # over the surface
    assert data.lic_texture(surface.id, mesh, shown) is texture  # kept
    session.set_time(1.0)  # flowing: another phase
    assert data.lic_texture(surface.id, mesh, shown) is not texture
    session.set_property(surface.id, "lic_flowing", False)
    still = data.lic_texture(surface.id, mesh, shown)
    session.set_time(0.5)
    assert data.lic_texture(surface.id, mesh, shown) is still
    cut = session.add_slice("y")
    session.set_property(cut, "lic_of", "velocity")
    mesh = data.load(cut)
    shown = data.display(cut, mesh)
    texture = data.lic_texture(cut, mesh, shown)
    assert texture is not None and len(texture.positions) == 2 * mesh.n_points  # both sides
    session.set_plan_view(True, "top")
    assert data.lic_texture(cut, mesh, data.display(cut, mesh)) is None


def test_the_flow_texture_goes_to_blender(tmp_path):
    from lagoonviz.render.pathtrace import export_scene

    session = Session()
    session.open_case(_run(tmp_path))
    surface = next(i for i in session.scene if i.kind == "free_surface")
    session.set_property(surface.id, "lic_of", "velocity")
    session.set_property(surface.id, "lic_size", 200)
    path = export_scene(session, tmp_path / "w", [0.5], (64, 36), "diorama", 4, foam=False)
    scene = json.loads(path.read_text())
    objects = scene["frames"][0]["objects"]
    [(index, entry)] = [(k, o) for k, o in enumerate(objects) if o["name"].endswith("#lic")]
    assert entry["texture"]
    with np.load(tmp_path / "w" / "frame_00000.npz") as arrays:
        assert arrays[f"image_{index}"].shape[2] == 4
        assert arrays[f"uv_{index}"].shape == (len(arrays[f"positions_{index}"]), 2)


def test_grid_size():
    assert lic.grid_size(100.0, 50.0, 800) == (800, 400)
    assert lic.grid_size(1.0, 100.0, 800) == (8, 800)
    assert lic.plane_axes("slice", "x") == (1, 2) and lic.plane_axes("body") is None
