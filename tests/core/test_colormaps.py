# Architect: Hans Bihs
"""Colour maps: the rainbow is Turbo, as SEASTATE's maps (without its darkest ends,
yellow and orange wider)."""

import numpy as np
import pytest

from lagoonviz.core.colormaps import lut


def test_rainbow_is_turbo():
    table = lut("rainbow", 256)[:, :3]
    # Turbo's own darkest ends cut off: blue and red, not near black
    assert np.allclose(table[0], np.array([0x45, 0x59, 0xCB]) / 255, atol=1e-6)
    assert np.allclose(table[-1], np.array([0xC3, 0x25, 0x03]) / 255, atol=1e-6)
    assert table[0].max() > 0.6 and table[-1].max() > 0.6
    # lightness rises to the yellow-green middle and falls again, without bands
    light = table @ np.array([0.2126, 0.7152, 0.0722])
    top = int(np.argmax(light))
    assert 90 < top < 150
    assert np.all(np.diff(light[: top - 5]) > -2e-3) and np.all(np.diff(light[top + 5 :]) < 2e-3)
    assert np.allclose(lut("jet"), lut("rainbow"))  # the old name leads here
    try:
        from matplotlib import colormaps
    except ImportError:
        return
    knots = np.array([(0, 0.10), (0.38, 0.42), (0.47, 0.56), (0.875, 0.80), (1, 0.90)])
    along = np.interp(np.linspace(0, 1, 256), knots[:, 0], knots[:, 1])
    reference = colormaps["turbo"](along)[:, :3]
    assert np.abs(table - reference).max() < 6 / 255


def test_turbo_is_the_whole_map():
    """ "turbo", beside "rainbow": Google's map as it is, near-black blue to dark red."""
    table = lut("turbo", 256)[:, :3]
    assert np.allclose(table[0], np.array([0x30, 0x12, 0x3B]) / 255, atol=1e-6)
    assert np.allclose(table[-1], np.array([0x7A, 0x04, 0x03]) / 255, atol=1e-6)
    assert not np.allclose(table, lut("rainbow", 256)[:, :3], atol=0.1)
    colormaps = pytest.importorskip("matplotlib").colormaps
    reference = colormaps["turbo"](np.linspace(0, 1, 256))[:, :3]
    assert np.abs(table - reference).max() < 1.5 / 255


def test_turbo_stays_turbo_in_a_session(tmp_path):
    """Chosen for the free surface it is kept as "turbo", not turned into "rainbow"."""
    from reef3d_fixtures import make_run

    from lagoonviz.core import Session

    s = Session()
    s.open_case(make_run(tmp_path / "run", frames=2, volume=False))
    water = next(i for i in s.scene if i.kind == "free_surface")
    s.set_property(water.id, "colormap", "turbo")
    assert s.scene.get(water.id).properties["colormap"] == "turbo"
    path = tmp_path / "s.lagoon"
    s.save(path)
    again = Session()
    again.load(path)
    assert again.scene.get(water.id).properties["colormap"] == "turbo"


def test_seabed_meets_at_the_still_water_level():
    """ "seabed": blues below the still water level (the deepest darkest), sand above
    (the shore lightest), wherever the level lies in the range; a depth the other
    way up."""
    from lagoonviz.core.colormaps import hinged, split_hinge

    name = hinged("seabed", 1.95, -18.0, 3.0)
    assert split_hinge(name) == ("seabed", 0.95, False)
    table = lut(name, 2101)[:, :3]  # (a value every 1 cm)
    below, above = table[1994], table[1996]  # 1.94 and 1.96 m
    assert below[2] > below[0] and above[0] > above[2]  # blue, then sand
    assert table[0].sum() < below.sum() and table[-1].sum() < above.sum()  # darker away
    # a level above the range: all water; below it: all land
    water = lut(hinged("seabed", 5.0, -18.0, 3.0), 8)[:, :3]
    assert np.all(water[:, 2] > water[:, 0])
    land = lut(hinged("seabed", -30.0, -18.0, 3.0), 8)[:, :3]
    assert np.all(land[:, 0] > land[:, 2])
    # a depth: water where it is positive
    depth = lut(hinged("seabed", 0.0, -3.0, 18.0, water_above=True), 2101)[:, :3]
    assert depth[-1][2] > depth[-1][0] and depth[0][0] > depth[0][2]
    assert hinged("viridis", 1.0, 0.0, 2.0) == "viridis"


def test_the_bed_in_seabed_colours(tmp_path):
    """A bed coloured by its elevation: its halves meet at the run's still water
    level, in the 3D view and on its colour bar alike; by its depth at 0, water the
    positive side; the automatic range as the values are (not symmetric)."""
    from reef3d_fixtures import make_run

    from lagoonviz.core import Session
    from lagoonviz.core.colormaps import split_hinge
    from lagoonviz.core.data.manager import PERCENTILES
    from lagoonviz.core.legend import colour_bars

    s = Session()
    s.open_case(make_run(tmp_path / "run", frames=2, volume=False))
    bed = next(i for i in s.scene if i.kind == "bathymetry")
    assert bed.properties["colormap"] == "seabed" and bed.properties["variable"] == "depth"
    s.set_property(bed.id, "variable", "elevation")
    mesh = s.data.load(bed.id)
    shown = s.data.display(bed.id, mesh)
    level = s.data.still_water_level(bed.id, mesh)
    _, at, above = split_hinge(shown.colormap)
    assert not above and at == np.clip((level - shown.vmin) / (shown.vmax - shown.vmin), 0, 1)
    bar = next(b for b in colour_bars(s) if b.item_id == bed.id)
    assert bar.colormap == shown.colormap
    assert s.data.range_mode(bed.id) == PERCENTILES
    s.set_property(bed.id, "variable", "depth")
    assert split_hinge(s.data.display(bed.id, mesh).colormap)[2]


def test_a_bed_without_a_depth_of_its_own(tmp_path):
    """A bed whose output has no depth or elevation (SFLOW's, CFD's bed from the
    volume, DIVEMesh's): made as LAGOON shows it, the depth from the still water
    level of the run (or ctrl.txt's F 60), so every solver's bed opens by depth."""
    from reef3d_fixtures import DEPTH, make_run

    from lagoonviz.core import Session

    s = Session()
    s.open_case(make_run(tmp_path / "run", frames=2, volume=False))
    bed = next(i for i in s.scene if i.kind == "bathymetry")
    dataset = s.data.dataset(bed.id)
    dataset.components = {
        k: v for k, v in dataset.components.items() if k not in ("depth", "elevation")
    }
    assert {"depth", "elevation"} <= set(s.data.variable_choices(bed.id))
    key = s.data.frame_key(bed.id)
    assert key.bed_level == s.data.bed_water_level(bed.id) == pytest.approx(DEPTH)
    mesh = s.data.load(bed.id)
    z = mesh.points[:, 2]
    np.testing.assert_allclose(mesh.point_data["depth"], DEPTH - z, atol=1e-6)
    np.testing.assert_allclose(mesh.point_data["elevation"], z)
    shown = s.data.display(bed.id, mesh)
    assert shown.values is not None and shown.colormap.startswith("seabed@")
    assert shown.default_colours
