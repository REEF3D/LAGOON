# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A small harbour as SFLOW writes it: a bed with land on both sides, flat water, a ship
that sails 10 m between two outputs and a buoy. Made up, for the tests of the Harbour look."""

from pathlib import Path

import numpy as np
from reef3d_fixtures import write_parallel, write_piece

LEVEL = 5.0


def hull(length=120.0, beam=18.0, draft=7.0, deck=6.0) -> np.ndarray:
    """(n, 3, 3) triangles of a hull with a pointed bow at +x, z from the waterline."""
    x = np.linspace(-0.5, 0.5, 25)
    half = 0.5 * beam * np.where(x < 0.25, 1.0, np.sqrt(np.clip((0.5 - x) / 0.25, 0, 1)) + 1e-3)
    x = x * length
    rings = [np.stack([x, s * half, np.full_like(x, z)], 1) for s, z in _RING(draft, deck)]
    out = []
    for a, b in zip(rings, rings[1:] + rings[:1], strict=True):
        out.append(np.stack([a[:-1], a[1:], b[1:]], 1))
        out.append(np.stack([a[:-1], b[1:], b[:-1]], 1))
    q = [r[0] for r in rings]
    out.append(np.array([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]))  # the transom
    return np.concatenate(out)


def _RING(draft, deck):
    return ((1, -draft), (1, deck), (-1, deck), (-1, -draft))


def buoy(at, size=6.0) -> np.ndarray:
    p = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    t = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4]]
    return (size * p + np.asarray(at, float))[np.array(t)]


def bed(x, y):
    """Land along y > 150 (a quay's wall there) and a beach towards y = -200."""
    return np.where(y > 150, 4.0, np.clip(-12.0 + 0.15 * np.maximum(-y - 80, 0), -12, 4)) + LEVEL


def tube(a, b, radius, end=None, sides=24) -> np.ndarray:
    """(n, 3, 3) triangles of a round bar from a to b, closed at both ends."""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0))
    u /= np.linalg.norm(u)
    t = np.linspace(0, 2 * np.pi, sides + 1)
    n = np.cos(t)[:, None] * u + np.sin(t)[:, None] * np.cross(d, u)
    p, q = a + radius * n, b + (radius if end is None else end) * n
    out = [np.stack([p[:-1], p[1:], q[1:]], 1), np.stack([p[:-1], q[1:], q[:-1]], 1)]
    out += [
        np.stack([np.broadcast_to(m, (sides, 3)), r[:-1], r[1:]], 1) for m, r in ((a, p), (b, q))
    ]
    return np.concatenate(out)


def semi(at) -> np.ndarray:
    """A floater of three columns round one in the middle, for a turbine of 15 MW."""
    parts = [tube((0, 0, -20), (0, 0, 15), 5.0)]
    for angle in np.radians([60, 180, 300]):
        e = 52 * np.array([np.cos(angle), np.sin(angle), 0])
        parts += [
            tube(e + (0, 0, -20), e + (0, 0, 15), 6.25),
            tube((0, 0, -17), e + (0, 0, -17), 3),
        ]
        parts.append(tube((0, 0, 13), e + (0, 0, 13), 0.5))
    return np.concatenate(parts) + np.asarray(at, float)


def ring(at, wide=50.0, thick=0.3) -> np.ndarray:
    """A floating collar."""
    a = np.linspace(0, 2 * np.pi, 65)
    p = 0.5 * wide * np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    return np.concatenate([tube(p[k], p[k + 1], thick) for k in range(64)]) + np.asarray(at, float)


def make(folder: Path, shapes=None, sea: float = 0.0) -> Path:
    """The harbour in ``folder``; or ``shapes`` (output -> bodies' triangles) in it, and for
    ``sea`` [m] open water of that depth in waves instead, five times as wide."""
    folder.mkdir(exist_ok=True)
    (folder / "ctrl.txt").write_text("N 40 3\nP 30 1.0\nP 10 1\nA 10 2\n")
    x, y = np.meshgrid(np.arange(-300, 301, 20.0), np.arange(-200, 201, 20.0), indexing="ij")
    nx, ny = x.shape
    q = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = (m.ravel() for m in (q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]))
    t = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    z = bed(x, y) if not sea else np.full_like(x, LEVEL - sea)
    if sea:
        x, y = 5 * x, 5 * y
    if shapes is None:

        def shapes(k):
            return hull() + (10.0 * k, 60, LEVEL), buoy((0, -40, LEVEL))

    wet = z < LEVEL - 0.5

    def surface(name, tag, k, height, data):
        out = folder / name
        out.mkdir(exist_ok=True)
        piece = f"REEF3D-SFLOW-{tag}-{k:08d}-000001.vtp"
        points = np.stack([x.ravel(), y.ravel(), height.ravel()], 1).astype(np.float32)
        data = {n: v.astype(np.float32) for n, v in data.items()}
        offsets = np.arange(1, len(t) + 1) * 3
        write_piece(out / piece, "PolyData", points, data, t.ravel(), offsets)
        sizes = {n: (v.shape[1] if v.ndim == 2 else 1) for n, v in data.items()}
        write_parallel(out / f"REEF3D-SFLOW-{tag}-{k:08d}.pvtp", "PolyData", [piece], sizes)

    bodies = folder / "REEF3D_SFLOW_6DOF_VTP"
    bodies.mkdir(exist_ok=True)
    for k in range(2):
        surface(
            "REEF3D_SFLOW_VTP_BED",
            "BED",
            k,
            z,
            {"elevation": z.ravel(), "depth": (LEVEL - z).ravel()},
        )
        eta = np.where(
            wet, 1.2 * np.sin(0.02 * x - 0.5 * k) if sea else 0.05 * np.sin(0.1 * x), 0.0
        )
        surface(
            "REEF3D_SFLOW_VTP_FSF",
            "FSF",
            k,
            LEVEL + eta,
            {
                "velocity": np.zeros((x.size, 3)),
                "eta": eta.ravel(),
                "wetdry": wet.ravel().astype(float),
            },
        )
        for i, shape in enumerate(shapes(k)):
            p = shape.reshape(-1, 3).astype(np.float32)
            write_piece(
                bodies / f"REEF3D-6DOF-{i}-{k:06d}.vtp",
                "PolyData",
                p,
                {},
                np.arange(len(p)),
                np.arange(3, len(p) + 1, 3),
            )
    return folder
