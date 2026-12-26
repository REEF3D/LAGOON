# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What keeps LAGOON quick, by counting (not by the clock): what is read from the disk and
how often; and that the quick ways give what the plain ones do."""

import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest
from reef3d_fixtures import make_run

from lagoonviz.core import Session, sampling, statistics
from lagoonviz.core.data import near as near_module
from lagoonviz.core.data.mesh import corners
from lagoonviz.core.geo.tiles import GIVE_UP, TileCache, TileSource

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))
from benchmark_large import make  # noqa: E402


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """A stored surface of 300 x 210 points in 6 blocks, 5 outputs."""
    return make(tmp_path_factory.mktemp("store"), 300, 210, 5, 6, 0)


@pytest.fixture
def opened(store):
    session = Session()
    session.open_case(str(store))
    return session


def surface(session, role="free_surface"):
    case = next(i.id for i in session.scene if i.kind == "case")
    return session.data.case(case).by_role(role)


def count(monkeypatch, thing, name):
    """How often a method is called from now on."""
    calls = []
    real = getattr(thing, name)
    monkeypatch.setattr(thing, name, lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    return calls


# ------------------------------------------------------------------ the domain
def test_the_box_of_a_frame_is_read_once(opened, monkeypatch):
    dataset = surface(opened)
    calls = count(monkeypatch, type(dataset), "_read_bounds")
    low, high = dataset.bounds(1)
    for _ in range(5):
        again = dataset.bounds(1)
    assert len(calls) == 1 and np.array_equal(again[0], low) and np.array_equal(again[1], high)
    low[:] = 99.0  # (what is handed out may be changed)
    assert dataset.bounds(1)[0][0] != 99.0
    points = dataset.read(1, []).points
    assert np.allclose(dataset.bounds(1)[0], points.min(axis=0))
    assert np.allclose(dataset.bounds(1)[1], points.max(axis=0))
    assert dataset.bounds(-1)[0].tolist() == dataset.bounds(4)[0].tolist()


def test_the_domain_under_a_map_reads_nothing_again(opened, monkeypatch, tmp_path):
    case = next(i.id for i in opened.scene if i.kind == "case")
    monkeypatch.setattr(opened.data, "case_setup", lambda *_a, **_k: None)
    first = opened.data.backgrounds.domain(case)
    outputs = {type(d.output) for d in opened.data.case(case).datasets.values()}
    calls = [count(monkeypatch, kind, "heights") for kind in outputs]
    for _ in range(20):  # (it is asked for some ten times a picture)
        assert opened.data.backgrounds.domain(case) == first
    assert not any(calls)


def test_whether_a_case_is_a_flume_needs_no_heights(opened, monkeypatch):
    case = next(i.id for i in opened.scene if i.kind == "case")
    calls = count(monkeypatch, type(surface(opened).output), "heights")
    monkeypatch.setattr(opened.data, "case_setup", lambda *_a, **_k: None)
    opened.data._two_d.clear()
    assert opened.data.two_d_case(case) is False
    assert not calls


def test_the_corners_of_many_points():
    rng = np.random.default_rng(1)
    for n in (5, 9000, 30_001):
        points = rng.normal(size=(n, 3)).astype(np.float32)
        low, high = corners(points)
        assert np.array_equal(low, points.min(axis=0)) and np.array_equal(high, points.max(axis=0))
        points[n // 2, 1] = np.nan
        assert np.isnan(corners(points)[0]).tolist() == [False, True, False]


# ------------------------------------------------------------------ gauges, sections
@pytest.mark.parametrize("kind", ("gauges", "section"))
def test_only_the_cells_round_the_places_are_read(opened, monkeypatch, kind):
    dataset, bed = surface(opened), surface(opened, "bed")
    times = opened.data.dataset_times(dataset)
    x0, x1, y0, y1 = sampling.extent(dataset)

    def at(u, v):
        return x0 + u * (x1 - x0), y0 + v * (y1 - y0)

    places = [at(0.31, 0.42), at(0.37, 0.47)]
    if kind == "gauges":
        places += [at(0, 0), at(1, 1)]
    recipe = sampling.Recipe(kind, places)
    under = (bed, opened.data.dataset_times(bed)) if kind == "section" else None
    whole = count(monkeypatch, type(dataset), "_surface")
    monkeypatch.setattr(near_module, "LEAST", 1000)
    monkeypatch.setattr(near_module, "SHARE", 1.0)
    quick = sampling.sample(dataset, times, recipe, 0.0, under)
    if kind == "gauges":
        assert not whole
    monkeypatch.setattr(sampling, "near", lambda *_a: None)
    plain = sampling.sample(dataset, times, recipe, 0.0, under)
    assert len(whole) >= len(times)
    assert quick.values.keys() == plain.values.keys()
    for name, values in plain.values.items():
        assert np.array_equal(quick.values[name], values, equal_nan=True), name


def test_places_nearly_everywhere_are_read_whole(opened, monkeypatch):
    dataset = surface(opened)
    monkeypatch.setattr(near_module, "LEAST", 1000)
    x0, x1, y0, y1 = sampling.extent(dataset)
    grid = np.stack(np.meshgrid(np.linspace(x0, x1, 80), np.linspace(y0, y1, 60)), 2)
    assert near_module.near(dataset, grid.reshape(-1, 2)) is None
    assert near_module.near(object(), grid.reshape(-1, 2)) is None


# ------------------------------------------------------------------ statistics
def test_statistics_in_pieces_are_those_of_the_whole(opened, monkeypatch):
    dataset = surface(opened)
    times = opened.data.dataset_times(dataset)
    recipe = statistics.Recipe(dataset.key, 0.0, 0.0, [])
    whole, _ = statistics.compute(dataset, times, recipe)
    monkeypatch.setattr(statistics, "PIECE", 1009)
    pieces, _ = statistics.compute(dataset, times, recipe)
    eta = np.stack([dataset.read(k, ["eta"]).point_data["eta"] for k in range(len(times))])
    assert np.array_equal(whole.point_data["eta_max"], eta.max(axis=0))
    assert np.array_equal(
        whole.point_data["eta_time_of_max"], times[eta.argmax(axis=0)].astype(np.float32)
    )
    for name, values in whole.point_data.items():
        assert np.array_equal(values, pieces.point_data[name], equal_nan=True), name


def test_a_kept_map_reads_as_numpy_wrote_it(opened, tmp_path):
    dataset = surface(opened)
    recipe = statistics.Recipe(dataset.key, 0.0, 0.0, [])
    mesh, facts = statistics.compute(dataset, opened.data.dataset_times(dataset), recipe)
    back, told = statistics.load(statistics.save(tmp_path / "a.npz", mesh, facts, recipe))
    assert np.array_equal(back.points, mesh.points) and told["outputs"] == 5
    assert back.point_data.keys() == mesh.point_data.keys()


# ------------------------------------------------------------------ what the window waits for
def test_only_small_frames_are_waited_for(opened, tmp_path, monkeypatch):
    from lagoonviz.core.data import manager

    water = next(i.id for i in opened.scene if i.kind == "free_surface")
    assert opened.data.quick_to_read(water)
    monkeypatch.setattr(manager, "QUICK_POINTS", 1000)
    assert not opened.data.quick_to_read(water)
    opened.data.load(water)
    assert opened.data.quick_to_read(water)  # (at hand now)
    session = Session()  # VTK files: by their size
    session.open_case(str(make_run(tmp_path / "run", frames=2)))
    water = next(i.id for i in session.scene if i.kind == "free_surface")
    assert session.data.quick_to_read(water)
    monkeypatch.setattr(manager, "QUICK_BYTES", 10)
    assert not session.data.quick_to_read(water)


def test_changes_that_belong_together_are_told_together(tmp_path):
    session, told = Session(), []
    session.scene.gathered.append(lambda: told.append(len(session.scene)))
    session.open_case(str(make_run(tmp_path / "run", frames=2)))
    assert told == [len(session.scene)] and session.scene.gathering == 0
    session.undo()
    assert told[-1] == 0 and len(told) == 2


# ------------------------------------------------------------------ no network
def test_a_map_without_a_network_gives_up_soon(tmp_path):
    asked = []

    def nobody(url):
        asked.append(url)
        raise OSError("no route to host")

    source = TileSource("t", "T", "https://t.test/{z}/{x}/{y}", "", "")
    cache = TileCache(tmp_path, nobody)
    assert all(cache.tile(source, 8, k, 1) is None for k in range(100))
    assert len(asked) == GIVE_UP

    def none_here(url):
        asked.append(url)
        raise urllib.error.HTTPError(url, 404, "no such tile", None, None)

    asked.clear()  # the server answers: the next tile may well be there
    cache = TileCache(tmp_path, none_here)
    assert all(cache.tile(source, 8, k, 1) is None for k in range(40))
    assert len(asked) == 40
