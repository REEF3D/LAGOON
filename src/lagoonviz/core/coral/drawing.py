# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A case's coral.txt drawn in the 3D view of the set-up (no Qt).

A file of the builder is drawn from its description (the pile and the tower as
tubes, the RNA as a box); any other coral.txt by its members (their axes, rings of
the sections' diameters at the ends) and its bodies (a cross at the centre of
mass), placed in the case by ``fluid_coupling origin`` (or the still water above
x = y = 0)::

    segments, label_at = draw(text, water_level=40.0)
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.coral import load

RING = 12


def _numbers(words: list[str], key: str, count: int) -> list[float] | None:
    if key not in words:
        return None
    i = words.index(key)
    try:
        return [float(w) for w in words[i + 1 : i + 1 + count]]
    except ValueError:
        return None


def draw(
    text: str, water_level: float | None = None
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Line segments (n, 2, 3) of the structure in the case's coordinates, and
    where its label goes (above the top)."""
    model = load(text)
    if model is not None:
        if model.swl is None and water_level is not None:
            model.swl = water_level
        segs = model.outline()
        if not len(segs):
            return np.zeros((0, 2, 3)), (model.x, model.y, model.still_water)
        flat = segs.reshape(-1, 3)
        return segs, (float(model.x), float(model.y), float(flat[:, 2].max()) + 5.0)
    origin = np.array([0.0, 0.0, water_level or 0.0])
    diameters: dict[str, float] = {}
    members, bodies = [], []
    for line in text.splitlines():
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        if words[0] in ("fluid_coupling", "fluid_kinematics"):
            found = _numbers(words, "origin", 3)
            if found:
                origin = np.asarray(found)
        elif words[0] == "section" and len(words) > 1:
            D = _numbers(words, "D", 1)
            if D:
                diameters[words[1]] = D[0]
        elif words[0] in ("member", "morison", "strip_member") and "p1" in words and "p2" in words:
            p1, p2 = _numbers(words, "p1", 3), _numbers(words, "p2", 3)
            if p1 and p2:
                section = words[words.index("section") + 1] if "section" in words else ""
                D = _numbers(words, "D", 1)
                members.append((np.asarray(p1), np.asarray(p2), section, D[0] if D else 0.0))
        elif words[0] == "body":
            cog = _numbers(words, "cog", 3)
            bodies.append(np.asarray(cog) if cog else np.zeros(3))
    segs = []
    for p1, p2, section, D in members:
        a, b = origin + p1, origin + p2
        segs.append((a, b))
        D = D or diameters.get(section, 0.0)
        if D > 0:
            axis = b - a
            length = np.linalg.norm(axis)
            if length > 0:
                axis /= length
                helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
                u = np.cross(axis, helper)
                u /= np.linalg.norm(u)
                v = np.cross(axis, u)
                angles = np.linspace(0, 2 * np.pi, RING + 1)
                for centre in (a, b):
                    ring = centre + D / 2 * (
                        np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v)
                    )
                    segs += list(zip(ring[:-1], ring[1:], strict=True))
    for cog in bodies:
        c = origin + cog
        for axis in np.eye(3):
            segs.append((c - axis, c + axis))
    if not segs:
        return np.zeros((0, 2, 3)), tuple(origin)
    array = np.asarray(segs, float).reshape(-1, 2, 3)
    flat = array.reshape(-1, 3)
    top = flat[np.argmax(flat[:, 2])]
    return array, (float(top[0]), float(top[1]), float(top[2]) + 5.0)
