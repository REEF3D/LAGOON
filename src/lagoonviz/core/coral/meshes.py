# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The surfaces that coral.txt names, as edges for the 3D view (no Qt).

A body's STL (``shape``), the panel meshes of a hydrodynamic database computed by
CORAL's panel solver (``hydro ... panel``, and those of ``resistance`` and
``seakeeping``), the meshes of ``fk`` and ``hull_slam``: read from their files
(STL ASCII or binary, WAMIT's .gdf with its symmetry planes, NEMOH's .dat) or
made from the analytic shapes CORAL knows (sphere, vertical cylinder, box,
Wigley hull, below the still water z = 0), then scaled, turned about z and moved
as CORAL places them::

    edges = mesh_edges("hull.stl", folder, scale=1.0, rotz=0.0, at=(0, 0, 0))   # (n, 2, 3)
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

#: edges drawn of a mesh at most (a sample of the rest is left out)
MAX_EDGES = 20000
RING = 24


def _faces_edges(faces: list[np.ndarray]) -> np.ndarray:
    segs = []
    for f in faces:
        k = len(f)
        for i in range(k):
            a, b = f[i], f[(i + 1) % k]
            if not np.allclose(a, b):
                segs.append((a, b))
    if not segs:
        return np.zeros((0, 2, 3))
    # each inner edge is shared by two faces: draw it once
    seen, kept = set(), []
    for a, b in segs:
        ka, kb = tuple(np.round(a, 6)), tuple(np.round(b, 6))
        key = (ka, kb) if ka <= kb else (kb, ka)
        if key not in seen:
            seen.add(key)
            kept.append((a, b))
    edges = np.asarray(kept, float)
    if len(edges) > MAX_EDGES:
        edges = edges[np.linspace(0, len(edges) - 1, MAX_EDGES).astype(int)]
    return edges


def read_stl(path: Path) -> list[np.ndarray]:
    data = path.read_bytes()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            tri = np.frombuffer(data, dtype=np.uint8, count=50 * n, offset=84).reshape(n, 50)
            v = tri[:, 12:48].copy().view("<f4").reshape(n, 3, 3).astype(float)
            return list(v)
    faces, current = [], []
    for line in data.decode("utf-8", errors="replace").splitlines():
        words = line.split()
        if words[:1] == ["vertex"]:
            current.append([float(x) for x in words[1:4]])
            if len(current) == 3:
                faces.append(np.asarray(current))
                current = []
    return faces


def read_gdf(path: Path) -> list[np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    ulen = float(lines[1].split()[0]) if len(lines) > 1 else 1.0
    isx, isy = (int(float(w)) for w in lines[2].split()[:2])
    npan = int(float(lines[3].split()[0]))
    numbers = [float(w) for line in lines[4:] for w in line.split()]
    faces = [
        np.asarray(numbers[12 * i : 12 * i + 12]).reshape(4, 3) * ulen
        for i in range(npan)
        if len(numbers) >= 12 * i + 12
    ]
    if isx:
        faces += [f * [-1, 1, 1] for f in faces]
    if isy:
        faces += [f * [1, -1, 1] for f in faces]
    return faces


def read_nemoh(path: Path) -> list[np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    isym = int(lines[0].split()[1]) if len(lines[0].split()) > 1 else 0
    nodes: dict[int, list[float]] = {}
    k = 1
    while k < len(lines):
        w = lines[k].split()
        k += 1
        if not w:
            continue
        if int(w[0]) == 0:
            break
        nodes[int(w[0])] = [float(x) for x in w[1:4]]
    faces = []
    while k < len(lines):
        w = lines[k].split()
        k += 1
        if len(w) < 4:
            continue
        ids = [int(x) for x in w[:4]]
        if ids[0] == 0:
            break
        if all(i in nodes for i in ids):
            faces.append(np.asarray([nodes[i] for i in ids]))
    if isym:
        faces += [f * [1, -1, 1] for f in faces]
    return faces


def analytic(kind: str, p: list[float]) -> list[np.ndarray]:
    """Wire faces of CORAL's analytic panel meshes (below z = 0)."""
    faces: list[np.ndarray] = []
    t = np.linspace(0, 2 * math.pi, RING + 1)
    if kind == "sphere" and len(p) >= 1:
        R = p[0]
        for th in np.linspace(math.pi / 2, math.pi, 5)[:-1]:  # parallels
            r, z = R * math.sin(th), R * math.cos(th)
            faces.append(np.column_stack([r * np.cos(t), r * np.sin(t), np.full_like(t, z)])[:-1])
        for ph in np.linspace(0, 2 * math.pi, 9)[:-1]:  # meridians
            th = np.linspace(math.pi / 2, math.pi, 9)
            arc = np.column_stack(
                [R * np.sin(th) * math.cos(ph), R * np.sin(th) * math.sin(ph), R * np.cos(th)]
            )
            faces += [np.asarray([a, b]) for a, b in zip(arc[:-1], arc[1:], strict=True)]
    elif kind == "cylinder" and len(p) >= 2:
        R, draft = p[0], p[1]
        for z in (0.0, -draft):
            faces.append(np.column_stack([R * np.cos(t), R * np.sin(t), np.full_like(t, z)])[:-1])
        for a in t[:-1:3]:
            faces.append(np.asarray([[R * math.cos(a), R * math.sin(a), 0.0],
                                     [R * math.cos(a), R * math.sin(a), -draft]]))  # fmt: skip
    elif kind == "box" and len(p) >= 3:
        lx, ly, d = p[0] / 2, p[1] / 2, p[2]
        for z in (0.0, -d):
            faces.append(np.asarray([[-lx, -ly, z], [lx, -ly, z], [lx, ly, z], [-lx, ly, z]]))
        for x, y in ((-lx, -ly), (lx, -ly), (lx, ly), (-lx, ly)):
            faces.append(np.asarray([[x, y, 0.0], [x, y, -d]]))
    elif kind == "wigley" and len(p) >= 3:
        L, B, T = p[0], p[1], p[2]
        x = np.linspace(-L / 2, L / 2, 25)
        for z in np.linspace(0, -T, 5)[:-1]:
            y = 0.5 * B * (1 - 4 * x**2 / L**2) * (1 - z**2 / T**2)
            for sg in (1, -1):
                faces += [
                    np.asarray([[x[i], sg * y[i], z], [x[i + 1], sg * y[i + 1], z]])
                    for i in range(len(x) - 1)
                ]
        for xs in np.linspace(-L / 2, L / 2, 9)[1:-1]:
            z = np.linspace(0, -T, 9)
            y = 0.5 * B * (1 - 4 * xs**2 / L**2) * (1 - z**2 / T**2)
            section = np.column_stack([np.full_like(z, xs), y, z])
            faces.append(np.vstack([section, section[::-1] * [1, -1, 1]]))
    return faces


def mesh_edges(
    source: str,
    folder: str | Path | None = None,
    numbers: list[float] | None = None,
    scale: float = 1.0,
    rotz: float = 0.0,
    at=(0.0, 0.0, 0.0),
) -> np.ndarray:
    """The edges of a mesh file (relative to ``folder``) or of an analytic shape
    (``source`` its name, ``numbers`` its parameters), scaled, turned by ``rotz``
    degrees about z, then moved by ``at``; nothing when the file is not there."""
    if source in ("sphere", "cylinder", "box", "wigley"):
        faces = analytic(source, numbers or [])
    else:
        path = Path(source)
        if not path.is_absolute() and folder is not None:
            path = Path(folder) / path
        if not path.is_file():
            return np.zeros((0, 2, 3))
        suffix = path.suffix.lower()
        try:
            if suffix == ".stl":
                faces = read_stl(path)
            elif suffix == ".gdf":
                faces = read_gdf(path)
            elif suffix in (".dat", ".nemoh"):
                faces = read_nemoh(path)
            else:
                return np.zeros((0, 2, 3))
        except (OSError, ValueError, IndexError, struct.error):
            return np.zeros((0, 2, 3))
    edges = _faces_edges([np.asarray(f, float) for f in faces])
    if not len(edges):
        return edges
    c, s = math.cos(math.radians(rotz)), math.sin(math.radians(rotz))
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (edges * scale) @ turn.T + np.asarray(at, float)
