# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Weather, seasons, floods and people in the pictures of the Sea and Harbour looks."""

import numpy as np
import pytest

pytest.importorskip("pygfx")

import beach_case
from test_water import gpu

from lagoonviz.core import Session
from lagoonviz.core.legend import colour_bars
from lagoonviz.render.foam_layer import FoamLayer
from lagoonviz.render.movie import OffscreenView


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return beach_case.make(tmp_path_factory.mktemp("weather") / "beach")


def _picture(folder, time=4.0, sky=None, eye=(-15.0, 10.0, 18.0), to=(55.0, 22.0, 10.0), **options):
    session = Session()
    session.open_case(folder)
    session.set_sky(sky)
    session.set_sea_look(**{"grass": True, "camera": False, **options})
    view = OffscreenView(session, (320, 200), "sea", "perspective")
    view.render(time)
    camera = view.scene.camera
    camera.world.reference_up = (0, 0, 1)
    camera.local.position = eye
    camera.look_at(to)
    camera.depth_range = (0.2, 30000)
    view._camera_set = True
    return np.asarray(view.render(time)[..., :3], float), view, session


def test_silt_and_flotsam_are_made_only_when_asked_for(folder):
    session = Session()
    session.open_case(folder)
    plain = FoamLayer(session).picture(6.0)
    assert plain.silt is None and plain.highest is None and plain.debris is None
    session.set_sea_look(mud=0.5, debris=2.0)
    layer = FoamLayer(session)
    made = layer.picture(6.0)
    row, column, _ = layer.canvas.cells(np.array([[55.0, 20.0]]))
    # under water at the second output only: the line stays where it was
    assert made.silt[row[0], column[0]] == pytest.approx(beach_case.LEVEL + 1.0, abs=0.1)
    assert layer.picture(0.0).silt[row[0], column[0]] < -1e6
    xy, turns, kinds = made.debris
    assert len(xy) == len(turns) == len(kinds) > 0
    assert made.highest.max() == pytest.approx(beach_case.LEVEL + 1.0, abs=0.1)
    # in a film it drifts; in one that runs fast it would only flash up
    session.data.start_between(0.04)
    assert layer.picture(6.0).debris is not None
    session.data.start_between(2.0)
    assert layer.picture(6.0).debris is None and layer.picture(6.0).silt is not None


@gpu
def test_a_storm_is_darker_and_one_sees_less_far(folder):
    fair, _, _ = _picture(folder)
    storm, view, _ = _picture(folder, sky="storm")
    assert storm.mean() < 0.8 * fair.mean()
    assert view.scene._rain.group.visible
    again, _, _ = _picture(folder, sky="storm")
    assert np.abs(storm - again).max() <= 2


@gpu
def test_snow_lies_on_the_land_but_not_on_the_wet_beach(folder):
    eye, to = (70.0, 5.0, 22.0), (72.0, 25.0, 12.0)
    green, _, _ = _picture(folder, eye=eye, to=to)
    white, _, _ = _picture(folder, eye=eye, to=to, season="winter")
    a, b = green[130:170, 140:180].mean(axis=(0, 1)), white[130:170, 140:180].mean(axis=(0, 1))
    assert b.min() > 150 and np.ptp(b) < 40 and a[2] < 0.7 * b[2]


@gpu
def test_muddy_water_is_brown(folder):
    blue, _, _ = _picture(folder, time=0.0, eye=(5, 5, 25), to=(15, 20, 10))
    brown, _, _ = _picture(folder, time=0.0, eye=(5, 5, 25), to=(15, 20, 10), mud=1.0)
    assert blue[90:, :, 2].mean() > blue[90:, :, 0].mean()
    assert brown[90:, :, 0].mean() > brown[90:, :, 2].mean()


@gpu
def test_the_depth_has_its_colours_and_its_bar(folder):
    plain, _, session = _picture(folder, time=0.0)
    assert not [b for b in colour_bars(session, None, "sea") if "depth" in b.label.lower()]
    deep, view, session = _picture(folder, time=0.0, depths=5.0)
    bars = [b for b in colour_bars(session, None, "sea") if "depth" in b.label.lower()]
    assert len(bars) == 1 and (bars[0].vmin, bars[0].vmax) == (0.0, 5.0)
    assert np.abs(deep - plain).mean() > 3
    # the depth is the surface over the bed: 5 m at x = 0, none at the shore
    (_, shown), *_ = view.scene._seas()
    x = shown.display.positions[:, 0]
    along = shown.mesh.geometry.texcoords.data
    along = along if along.ndim == 1 else along[:, 0]
    assert along[x < 1].min() > 0.95 * along.max()
    assert along[(x > 47) & (x < 49)].max() < 0.1


@gpu
def test_people_stand_on_the_dry_ground(folder):
    _, view, session = _picture(folder, people=3.0)
    people = view.scene.scenery._crowd.people
    assert len(people)
    # (the water comes to x = 60 at the second output, not onto the terrace)
    assert np.all((people.at[:, 0] > 60) | (people.at[:, 1] > 40))
    ground = beach_case.bed(people.at[:, 0], people.at[:, 1])
    assert np.abs(people.at[:, 2] - ground).max() < 0.4
    session.set_sea_look(people=0.0)
    view.render(4.0)
    assert view.scene.scenery is None or view.scene.scenery.shown("crowd") is None


def _town(x, y):
    """The beach with a street of blocks on it, where no water comes to."""
    ground = 5.0 + x / 10.0
    for a, b, size, high in ((80, 9, 18, 10.5), (80, 43, 18, 11.0), (54, 24, 12, 9.0)):
        ground = np.where((abs(x - a) < size / 2) & (abs(y - b) < size / 2), 10.0 + high, ground)
    return ground


@pytest.fixture(scope="module")
def town(tmp_path_factory):
    before, beach_case.bed = beach_case.bed, _town
    try:
        return beach_case.make(tmp_path_factory.mktemp("town") / "town")
    finally:
        beach_case.bed = before


@gpu
def test_buildings_of_the_run_have_windows_only_when_asked_for(town):
    look = {"eye": (62.0, 30.0, 14.0), "to": (80.0, 9.0, 13.0), "grass": False}
    bare, view, _ = _picture(town, **look)
    assert view.scene.scenery is None or view.scene.scenery.shown("buildings") is None
    built, view, session = _picture(town, buildings=True, **look)
    assert view.scene.scenery.shown("buildings") is not None
    assert np.abs(built - bare).mean() > 4.0
    # at night there is light in some
    night, _, _ = _picture(town, sky="night", buildings=True, **look)
    dark, _, _ = _picture(town, sky="night", **look)
    glow = night[..., 0] - night[..., 2]
    assert glow.max() > 60 > (dark[..., 0] - dark[..., 2]).max()
    # exaggerated heights: the walls go with the bed
    bed = next(i for i in session.scene if i.kind == "bathymetry")
    session.set_exaggeration(bed.id, 2.0)
    view.render(4.0)
    drawn = view.scene.scenery.shown("buildings")
    assert drawn is not None
    session.set_sea_look(buildings=False)
    view.render(4.0)
    assert view.scene.scenery is None or view.scene.scenery.shown("buildings") is None


@gpu
def test_people_keep_off_the_walls(town):
    from lagoonviz.core import buildings

    _, view, _ = _picture(town, buildings=True, people=3.0)
    x, y = np.meshgrid(np.arange(0, 101, 2.0), np.arange(0, 61, 2.0), indexing="ij")
    bed = np.column_stack([x.ravel(), y.ravel(), _town(x, y).ravel()])
    walls = [b.outline for b in buildings.find(bed, beach_case.LEVEL)]
    assert len(walls) == 3
    people = view.scene.scenery._crowd.people.at
    assert len(people)
    for ring in walls:
        low, high = ring.min(0), ring.max(0)
        assert not np.all((people[:, :2] > low) & (people[:, :2] < high), axis=1).any()


@gpu
def test_streets_between_the_buildings(town):
    look = {"eye": (99.0, 26.0, 27.0), "to": (76.0, 25.9, 12.0), "grass": True}
    without, view, _ = _picture(town, buildings=True, streets=False, **look)
    assert view.scene.scenery.streets is None
    paved, view, session = _picture(town, buildings=True, **look)
    made = view.scene.scenery.streets
    assert made is not None and view.scene.scenery.street_map is not None
    # grey where grass and sand were
    changed = np.abs(paved - without).max(2) > 12
    assert changed.mean() > 0.01
    colours = paved[changed]
    assert np.ptp(colours, axis=1).mean() < 0.6 * np.ptp(without[changed], axis=1).mean()
    # a bed in the colours of a result shows these
    bed = next(i for i in session.scene if i.kind == "bathymetry")
    session.set_property(bed.id, "variable", "elevation")
    view.render(4.0)
    mesh = view.scene._shown[bed.id].mesh
    assert mesh.material._store.streets is None


def test_a_flood_that_starts_on_dry_ground_has_the_runs_own_level(tmp_path, monkeypatch):
    """Its first output has no water: the ground is not the still water level then."""
    monkeypatch.setattr(beach_case, "bed", lambda x, y: 20.0 + x / 10.0)
    monkeypatch.setattr(beach_case, "LEVEL", 0.0)
    monkeypatch.setattr(beach_case, "STANDS", (0.0, 0.0, 24.0, 25.0))
    session = Session()
    session.open_case(beach_case.make(tmp_path / "valley"))
    bed = next(i for i in session.scene if i.kind == "bathymetry")
    water = next(i for i in session.scene if i.kind == "free_surface")
    for item in (bed, water):
        assert session.data.case_water_level(item.id) == pytest.approx(0.0, abs=1e-3)
    mesh = session.data.load(water.id, 0.0)
    assert session.data.still_water_level(water.id, mesh) == pytest.approx(0.0, abs=1e-3)


#: houses of the beach town, as solids through the whole domain: along x and y
BLOCKS = ((71.0, 89.0, 4.0, 14.0), (71.0, 89.0, 36.0, 48.0), (52.0, 60.0, 20.0, 30.0))


@pytest.fixture(scope="module")
def solid_town(tmp_path_factory):
    """The beach with houses that are solids, no part of the bed, and a round tank."""
    from reef3d_fixtures import write_piece

    from lagoonviz.core.data.forcing import FORCING_VTP

    root = beach_case.make(tmp_path_factory.mktemp("solids") / "town")
    corners, square = [], [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)]
    square += [(k, (k + 1) % 4, (k + 1) % 4 + 4) for k in range(4)]
    square += [(k, (k + 1) % 4 + 4, k + 4) for k in range(4)]
    for x0, x1, y0, y1 in BLOCKS:
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        box = np.array([(*p, z) for z in (0.0, 60.0) for p in ring])
        corners.append(box[square].reshape(-1, 3))
    a = np.linspace(0, 2 * np.pi, 41)
    rim = np.column_stack([92 + 5 * np.cos(a), 25 + 5 * np.sin(a)])
    for z in (0.0, 18.0):
        corners += [
            np.array([(92, 25, z), (*p, z), (*q, z)])
            for p, q in zip(rim[:-1], rim[1:], strict=True)
        ]
    for p, q in zip(rim[:-1], rim[1:], strict=True):
        wall = np.array([(*p, 0.0), (*q, 0.0), (*q, 18.0), (*p, 18.0)])
        corners.append(wall[[0, 1, 2, 0, 2, 3]])
    points = np.concatenate(corners)
    ctrl = root / "ctrl.txt"  # (SFLOW has none of these solids)
    ctrl.write_text(ctrl.read_text().replace("A 10 2", "A 10 5"))
    file = root / FORCING_VTP
    file.parent.mkdir()
    n = len(points)
    write_piece(file, "PolyData", points, {}, np.arange(n), np.arange(3, n + 1, 3))
    return root


@gpu
def test_houses_that_are_solids(solid_town):
    look = {"eye": (62.0, 30.0, 16.0), "to": (80.0, 9.0, 14.0), "trees": True}
    bare, view, session = _picture(solid_town, **look)
    solid = next(i.id for i in session.scene if i.kind == "structure")
    assert view.scene.scenery is None or solid not in view.scene.scenery.hides
    built, view, session = _picture(solid_town, buildings=True, people=3.0, cars=2.0, **look)
    scenery = view.scene.scenery
    houses = scenery.houses()[1]
    assert len(houses) == 3
    assert all(h.top < 26.0 for h in houses)  # (not the 60 m of the columns)
    assert solid in scenery.hides
    assert scenery.shown(f"blocks {solid}") is not None
    others = scenery.shown(f"others {solid}")  # the tank stays what it is
    assert others is not None and len(others.children[0].geometry.indices.data) == 160
    assert scenery.streets is not None
    assert np.abs(built - bare).mean() > 8.0
    people = scenery._crowd.people.at
    assert len(people)
    for x0, x1, y0, y1 in BLOCKS:
        x, y = people[:, 0], people[:, 1]
        assert not ((x > x0) & (x < x1) & (y > y0) & (y < y1)).any()
    # exaggerated heights: the houses go with the ground, their walls as many times as high
    for item in session.scene:
        if item.kind in ("bathymetry", "structure", "free_surface"):
            session.set_exaggeration(item.id, 2.0)
    view.render(4.0)
    assert [h.top for h in scenery.houses()[1]] == pytest.approx([h.top for h in houses], abs=0.05)
    # the solids in one colour of a result, or without the option: as they were computed
    session.set_sea_look(buildings=False)
    view.render(4.0)
    assert solid not in scenery.hides and not scenery.blocks
    assert scenery.shown(f"blocks {solid}") is None and scenery.shown(f"others {solid}") is None


def test_a_film_of_a_flood_among_solids_goes_over_the_roofs(solid_town):
    from lagoonviz.core import auto_film

    session = Session()
    session.open_case(solid_town)
    session.set_sea_look(buildings=True)
    with_houses = auto_film.scout(session)
    session.set_sea_look(buildings=False)
    columns = auto_film.scout(session)
    assert max(p[:, 2].max() for p in columns.ground) == pytest.approx(60.0)
    assert max(p[:, 2].max() for p in with_houses.ground) < 32.0
