# Architect: Hans Bihs
"""Pictures between outputs: the water on by its own velocity, bodies on their way."""

import numpy as np
import pytest
from reef3d_fixtures import body_offset, make_run

from lagoonviz.core import Session
from lagoonviz.core.data.between import moved_between, water_between
from lagoonviz.core.data.manager import FrameCache, FrameKey
from lagoonviz.core.data.mesh import SurfaceMesh, grid_triangles

X, Y = np.meshgrid(np.linspace(0, 60, 121), np.linspace(0, 20, 21))
TRIANGLES = grid_triangles(*X.shape)
AMPLITUDE, LENGTH = 0.5, 30.0
K = 2 * np.pi / LENGTH
OMEGA = np.sqrt(9.81 * K)  # deep water: a period of 4.4 s
PERIOD = 2 * np.pi / OMEGA


def wave(t, velocity=True, **more):
    """A long-crested wave in deep water, with the velocity of its surface."""
    phase = K * X.ravel() - OMEGA * t
    z = AMPLITUDE * np.cos(phase)
    data = {"eta": z.astype(np.float32), **more}
    if velocity:
        u, w = OMEGA * z, AMPLITUDE * OMEGA * np.sin(phase)
        # the kinematic condition on the surface itself: w = d(eta)/dt + u d(eta)/dx
        w = w + u * (-AMPLITUDE * K * np.sin(phase))
        data["velocity"] = np.stack([u, 0 * u, w], 1).astype(np.float32)
    points = np.stack([X.ravel(), Y.ravel(), z], 1).astype(np.float32)
    return SurfaceMesh(points, TRIANGLES, data)


def error(mesh, t):
    inside = (X.ravel() > 2) & (X.ravel() < 58)
    return float(np.abs(mesh.points[:, 2] - wave(t).points[:, 2])[inside].max())


def test_the_water_follows_a_wave_between_outputs():
    h = PERIOD / 6
    a, b = wave(1.0), wave(1.0 + h)
    for s in (0.25, 0.5, 0.8):
        made = water_between(a, b, s, h)
        blend = np.abs(
            (1 - s) * a.points[:, 2] + s * b.points[:, 2] - wave(1 + s * h).points[:, 2]
        ).max()
        assert error(made, 1.0 + s * h) < 0.01 * AMPLITUDE
        assert error(made, 1.0 + s * h) < 0.1 * blend  # blending flattens the crests
        np.testing.assert_allclose(made.point_data["eta"], made.points[:, 2], atol=1e-6)
        assert made.triangles is TRIANGLES  # the same: not uploaded again
        assert made.normals.shape == made.points.shape
    # at the outputs: these
    np.testing.assert_allclose(water_between(a, b, 0.0, h).points, a.points, atol=1e-6)
    np.testing.assert_allclose(water_between(a, b, 1.0, h).points, b.points, atol=1e-6)


def test_water_without_a_velocity_that_explains_it():
    """None written, or a depth-averaged one: the curve through four outputs."""
    h, seen = PERIOD / 6, []
    outputs = [wave(1.0 + n * h, velocity=False) for n in (-1, 0, 1, 2)]

    def others():
        return (outputs[0], -h), (outputs[3], 2 * h)

    made = water_between(outputs[1], outputs[2], 0.5, h, others, lambda: seen.append(1))
    assert error(made, 1.0 + 0.5 * h) < 0.05 * AMPLITUDE
    flat = [wave(1.0 + n * h) for n in (0, 1)]
    for mesh in flat:
        mesh.point_data["velocity"][:, 2] = 0.0
    again = water_between(*flat, 0.5, h, others, lambda: seen.append(1))
    np.testing.assert_allclose(again.points, made.points, atol=1e-5)
    assert not seen  # six outputs a period: enough
    h = 0.3 * PERIOD
    few = [wave(1.0 + n * h, velocity=False) for n in (-1, 0, 1, 2)]
    ends = (few[0], -h), (few[3], 2 * h)
    water_between(few[1], few[2], 0.5, h, lambda: ends, lambda: seen.append(1))
    assert seen


def test_the_edge_of_the_water_goes_straight():
    h = PERIOD / 6
    wet = [np.ones(X.size, np.float32), np.ones(X.size, np.float32)]
    wet[1][:40] = 0.0
    a, b = wave(1.0, wetdry=wet[0]), wave(1.0 + h, wetdry=wet[1])
    made = water_between(a, b, 0.5, h)
    np.testing.assert_allclose(
        made.points[:40, 2], 0.5 * (a.points[:40, 2] + b.points[:40, 2]), atol=1e-6
    )
    np.testing.assert_allclose(made.point_data["wetdry"][:40], 0.5)


def test_nothing_between_different_points():
    a = wave(1.0)
    other = SurfaceMesh(a.points[:-1], a.triangles[:10], {})
    assert water_between(a, other, 0.5, 1.0) is None
    assert moved_between(a, other, 0.5, 1.0) is None
    ids = np.arange(len(a.points))
    left = SurfaceMesh(a.points, TRIANGLES, {"id": ids})
    came = SurfaceMesh(a.points, TRIANGLES, {"id": ids[::-1].copy()})
    assert moved_between(left, came, 0.5, 1.0) is None  # other particles


def test_a_body_moves_on_a_smooth_curve():
    box = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.uint32)

    def at(t):
        return SurfaceMesh(box + np.float32([2 * t, 0, np.sin(t)]), faces, {})

    h = 0.8
    made = moved_between(
        at(1), at(1 + h), 0.5, h, lambda: ((at(1 - h), -h), (at(1 + 2 * h), 2 * h))
    )
    np.testing.assert_allclose(made.points, at(1 + h / 2).points, atol=0.01)
    still = moved_between(at(1), at(1), 0.5, h)
    np.testing.assert_array_equal(still.points, at(1).points)


@pytest.fixture
def session(tmp_path):
    session = Session()
    session.open_case(
        make_run(tmp_path / "run", solver="FNPF", frames=6, print_interval=0.5, objects=True)
    )
    return session


def item(session, kind):
    return next(i.id for i in session.scene if i.kind == kind)


def test_only_what_is_drawn_is_between(session):
    data = session.data
    water, body = item(session, "free_surface"), item(session, "body")
    plain = data.frame_key(water, 1.2)
    assert data.drawn_key(water, 1.2) == plain and plain.index == 2  # off: the outputs
    data.start_between(0.04)
    key = data.drawn_key(water, 1.2)
    assert key.index == 2 and key.share == pytest.approx(0.4) and "velocity" in key.arrays
    assert data.frame_key(water, 1.2) == plain  # values and plots: the output
    assert data.probe_key(water, 1.2).share == 0.0
    assert data.drawn_key(water, 1.5).share == 0.0  # at an output: it
    assert data.drawn_key(water, 2.5).share == 0.0  # after the last one: it
    np.testing.assert_array_equal(data.load_drawn(water, 1.5).points, data.load(water, 1.5).points)
    here = data.load_drawn(body, 1.25).points.mean(0)
    ends = [data.load(body, t).points.mean(0) for t in (1.0, 1.5)]
    assert min(e[2] for e in ends) < here[2] < max(e[2] for e in ends)
    moved = body_offset(2.5) - body_offset(2)
    assert here[2] - ends[0][2] == pytest.approx(moved[2], abs=0.02)
    assert data.picture_interval() == 0.04
    data.between = False
    assert data.drawn_key(water, 1.2) == plain


def test_outputs_missing_are_not_joined(tmp_path):
    run = make_run(tmp_path / "run", solver="FNPF", frames=12, print_interval=0.5, volume=False)
    for path in run.rglob("*FSF-*"):
        if int(path.name.split("-")[3][:8]) in (4, 5, 6, 7):
            path.unlink()
    session = Session()
    session.open_case(run)
    water = item(session, "free_surface")
    session.data.start_between(0.04)
    assert session.data.drawn_key(water, 1.2).share > 0
    assert session.data.drawn_key(water, 2.6).share == 0.0  # 2 s without: as it was
    assert session.data.drawn_key(water, 4.2).share > 0


def test_what_is_not_smooth_is_said(session):
    data = session.data
    water = item(session, "free_surface")
    data.start_between(0.04)
    for t in (0.2, 0.7, 1.2):
        data.load_drawn(water, t)
    assert data.between_note() == ""
    steps = next(v for k, v in data._between_steps.items() if "free_surface" in k[1])
    steps[2].update(steps[0])
    assert "guess" in data.between_note()
    data.start_between(0.04)
    assert data.between_note() == ""


def test_the_cache_keeps_the_outputs():
    mesh = wave(0.0)
    size = FrameCache.size_of(mesh)
    cache = FrameCache(max_bytes=60 * size)
    outputs = [FrameKey("c", "d", k, ()) for k in range(4)]
    for key in outputs:
        cache.put(key, mesh)
    for n in range(200):
        cache.put(FrameKey("c", "d", 0, (), share=(n + 1) / 300), mesh)
    assert all(key in cache for key in outputs)
    assert len(cache) <= 4 + 15 + 1 and cache.nbytes == len(cache) * size


def test_times_of_a_smooth_film(session, tmp_path):
    from lagoonviz.render.movie import frame_times, smooth_times

    times = smooth_times(session, fps=25, speed=1.0)
    assert len(times) == 63 and times[0] == 0.0 and times[-1] == pytest.approx(2.48)
    assert np.diff(times) == pytest.approx(0.04)
    assert len(smooth_times(session, 1, 3, fps=25, speed=0.5)) == 51  # slow motion
    session.set_play_range(0.5, 1.5)
    assert smooth_times(session, fps=10)[0] == frame_times(session)[0]
    with pytest.raises(ValueError):
        smooth_times(session, speed=0)


def test_the_speed_suits_the_run(tmp_path):
    from lagoonviz.core.playback import fitting_speed, span
    from lagoonviz.render.movie import film_speed, smooth_count, smooth_times

    assert fitting_speed(0.5, 190.0) == 1.0  # waves
    assert fitting_speed(600.0, 86400.0) == 2000.0  # a surge
    assert fitting_speed(3600.0, 5 * 86400.0) == 10000.0
    assert fitting_speed(0.01, 0.5) == 0.1  # a dam break
    assert fitting_speed(None, None) == 1.0 == fitting_speed(0.0, 0.0)
    assert [span(v) for v in (0.5, 90, 600, 10800, 432000)] == [
        "0.5 s", "90 s", "10 min", "3 h", "5 days",
    ]  # fmt: skip
    session = Session()
    session.open_case(
        make_run(tmp_path / "s", solver="SFLOW", frames=20, print_interval=600.0, volume=False)
    )
    assert film_speed(session) == 2000.0
    assert len(smooth_times(session)) == 143  # 6 s of film, not three hours
    assert smooth_count(session, None, None, 25, 1.0) == 285001  # at once
    with pytest.raises(ValueError, match="2000 suits"):
        smooth_times(session, speed=1.0)
    # far slower than the outputs: still a picture between them
    water = item(session, "free_surface")
    session.data.start_between(0.04)
    assert 0 < session.data.drawn_key(water, 0.04).share < 1e-4


def test_what_goes_wrong_between_leaves_the_output(session, monkeypatch, caplog):
    from lagoonviz.core.data import between

    data, water = session.data, item(session, "free_surface")
    data.start_between(0.04)

    def broken(*args, **more):
        raise RuntimeError("broken")

    monkeypatch.setattr(between, "water_between", broken)
    for t in (1.2, 1.24):
        np.testing.assert_array_equal(
            data.load_drawn(water, t).points, data.load(water, 1.0).points
        )
    assert len([r for r in caplog.records if "stays at its outputs" in r.message]) == 1
    monkeypatch.setattr(data, "_key_between", broken)
    assert data.drawn_key(water, 1.2) == data.frame_key(water, 1.2)
