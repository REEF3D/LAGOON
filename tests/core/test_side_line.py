"""A surface's line in the 2D views from a side (free surface and bed, "side_line")."""

import numpy as np
import pytest

from lagoonviz.core import Session


@pytest.mark.parametrize("kind", ["free_surface", "bathymetry"])
def test_a_surface_is_a_line_of_its_width_in_side_views_only(reef3d_run, kind):
    s = Session()
    s.open_case(reef3d_run)
    item = next((i.id for i in s.scene if i.kind == kind), None) or s.add_item(kind)
    mesh = s.data.load(item)
    shown = s.data.display(item, mesh)
    s.set_plan_view(True, "right")
    assert s.data.side_line(item, mesh, shown) is None  # off by default

    s.set_property(item, "side_line", 4.0)
    line = s.data.side_line(item, mesh, shown)
    assert line is not None and line.width == 4.0 and line.color.startswith("#")
    # the rim of the surface: edges of one triangle each, between points of the surface
    rim = line.segments.reshape(-1, 3)
    assert len(line.segments)
    assert np.isin(rim.round(4), shown.positions.round(4)).all()
    triangles = np.asarray(shown.triangles, np.int64)
    edges = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert len(line.segments) == int((counts == 1).sum())

    # not from the top; not in 3D for a surface that is not a strip (the fixture's)
    for on, side in ((True, "top"), (False, "right")):
        s.set_plan_view(on, side)
        assert s.data.side_line(item, mesh, shown) is None
    s.set_plan_view(True, "front")
    assert s.data.side_line(item, mesh, shown) is not None


def test_other_items_have_no_side_line(reef3d_run):
    s = Session()
    s.open_case(reef3d_run)
    item = next(i.id for i in s.scene if i.kind == "volume")
    mesh = s.data.load(item)
    s.set_plan_view(True, "right")
    assert s.data.side_line(item, mesh, s.data.display(item, mesh)) is None


def test_a_2d_strip_has_its_line_in_the_3d_view_too():
    from lagoonviz.core.data.manager import _strip

    x = np.linspace(0.0, 30.0, 31)
    strip = np.array([(xi, yi, 0.4) for yi in (0.0, 0.01) for xi in x])
    assert _strip(strip)
    assert _strip(strip[:, [1, 0, 2]])  # across x
    wide = np.array([(xi, yi, 0.4) for yi in (0.0, 0.5, 1.0) for xi in x])
    assert not _strip(wide)
    assert not _strip(np.zeros((0, 3)))
