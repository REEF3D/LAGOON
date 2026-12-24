# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""White water of standing waves and jumps (lagoonviz.core.rapids), and whether a surface's
shape stands or moves on."""

import numpy as np
import pytest

from lagoonviz.core.rapids import G, pattern_speed, white_water


def _surface(z, u, v, h, step):
    ny, nx = z.shape
    y, x = np.mgrid[0:ny, 0:nx] * step
    points = np.stack([x, y, z], -1).reshape(-1, 3)
    i = np.arange(nx * ny).reshape(ny, nx)
    quads = [i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]]
    faces = np.concatenate(
        [np.stack([quads[k] for k in c], -1).reshape(-1, 3) for c in ((0, 1, 2), (0, 2, 3))]
    )
    velocity = np.stack([u, v, 0 * u], -1).reshape(-1, 3)
    return points, faces, velocity, h.reshape(-1)


def _jump(scale=1.0):
    """A hydraulic jump at x = 20: 0.4 m at Fr = 2.5 to its sequent depth."""
    x = np.tile(np.arange(0, 40, 0.25), (24, 1))
    h1, fr = 0.4, 2.5
    h2 = 0.5 * h1 * (np.sqrt(1 + 8 * fr**2) - 1)
    q = h1 * fr * np.sqrt(G * h1)
    h = h1 + (h2 - h1) / (1 + np.exp(-(x - 20) / 0.4))
    root = np.sqrt(scale)
    return _surface(h * scale, q / h * root, 0 * x, h * scale, 0.25 * scale), x.reshape(-1)


def test_a_jump_is_white_where_it_stands_and_in_every_size():
    (points, faces, velocity, depth), x = _jump()
    white = white_water(points, faces, velocity, depth)
    assert white[np.abs(x - 20) < 0.6].min() > 0.9
    assert white[(x > 25) & (x < 38)].max() < 0.02  # quiet water behind it
    (points, faces, velocity, depth), _ = _jump(0.05)  # a flume's, by Froude
    assert white_water(points, faces, velocity, depth) == pytest.approx(white, abs=1e-6)


def test_a_sea_and_a_tide_have_none():
    """Waves on their way run up and down and together too: not white by this."""
    x = np.tile(np.arange(0, 200, 1.0), (30, 1))
    k, a, d = 2 * np.pi / 50, 2.0, 15.0
    omega = np.sqrt(G * k * np.tanh(k * d))
    eta = a * np.cos(k * x)
    u = a * omega / np.tanh(k * d) * np.cos(k * x)
    assert not white_water(*_surface(eta, u, 0 * x, d + eta, 1.0)).any()
    assert not white_water(*_surface(0 * x, 0 * x + 2.0, 0 * x, 0 * x + d, 1.0)).any()


def test_dry_land_and_films_of_water_have_none():
    (points, faces, velocity, depth), x = _jump()
    depth = np.where(x < 10, 0.0, depth)  # dry
    points[x < 10, 2] = np.nan
    white = white_water(points, faces, velocity, depth)
    assert not white[x < 10].any() and np.isfinite(white).all() and white.max() > 0.9
    film = white_water(points, faces, velocity, np.where(x > 25, depth, 0.01))
    assert not film[x < 24.9].any()


@pytest.mark.parametrize(("speed", "dt"), [(0.0, 5.0), (8.0, 0.2), (-1.5, 1.0)])
def test_the_speed_of_a_shape(speed, dt):
    y, x = np.mgrid[0:60, 0:200] * 1.0

    def eta(t):
        return np.exp(-(((x - 80 - speed * t) / 6) ** 2)) + 0.4 * t  # (all of it rises too)

    sure, u, v = pattern_speed(eta(0), eta(dt), dt, 1.0)
    crest = np.abs(x - 80) < 4
    assert sure[crest].min() > 0.95
    assert u[crest].mean() == pytest.approx(speed, abs=0.05 + 0.05 * abs(speed))
    assert np.abs(v[crest]).max() < 1e-6


def test_what_two_outputs_cannot_tell():
    y, x = np.mgrid[0:60, 0:200] * 1.0
    a, b = (np.exp(-(((x - at) / 6) ** 2)) for at in (80, 110))
    assert pattern_speed(a, b, 3.0, 1.0)[0][:, 76:84].max() < 0.05  # another place altogether
    assert not pattern_speed(0 * x, 0 * x, 1.0, 1.0)[0].any()  # a plain surface has no shape
