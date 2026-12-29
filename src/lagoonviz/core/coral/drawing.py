# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A case's coral.txt drawn in the 3D view of the set-up (no Qt).

A file of a template is drawn from its description (the pile and the tower as
tubes, the RNA as a box); any other coral.txt part by part (:func:`draw_parts`):
members and strip members as their axes with rings of their diameters at the
ends, bodies, points and joints as crosses, springs, mooring lines, winches and PTOs
as lines between their ends, shells as their outline, rotors as their hub ring and
shaft. It is placed in the case by ``fluid_coupling origin``; without it the frames of
CORAL and REEF3D are the same (a model that does not take REEF3D's fluid: the still
water above x = y = 0). What hangs on a body with an ``offset`` (a decay test) is drawn
where the run starts::

    segments, label_at = draw(text, water_level=40.0)
    by_item, label_at = draw_parts(text, water_level=40.0)   # item index -> segments
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.coral import load

RING = 12


def draw(
    text: str, water_level: float | None = None, folder=None, size: float = 0.0
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Line segments (n, 2, 3) of the structure in the case's coordinates, and
    where its label goes (above the top); ``folder``: where the files of coral.txt
    are (its meshes drawn); ``size``: the case's length (small crosses in a flume)."""
    model = load(text)
    if model is not None:
        if model.swl is None and water_level is not None:
            model.swl = water_level
        segs = model.outline()
        if not len(segs):
            return np.zeros((0, 2, 3)), (model.x, model.y, model.still_water)
        flat = segs.reshape(-1, 3)
        return segs, (float(model.x), float(model.y), float(flat[:, 2].max()) + 5.0)
    by_item, label_at = draw_parts(text, water_level, folder, size)
    if not by_item:
        return np.zeros((0, 2, 3)), label_at
    return np.concatenate(list(by_item.values())), label_at


def _ring(a: np.ndarray, b: np.ndarray, D: float, at: np.ndarray) -> list:
    axis = b - a
    length = np.linalg.norm(axis)
    if length <= 0 or D <= 0:
        return []
    axis = axis / length
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.linspace(0, 2 * np.pi, RING + 1)
    ring = at + D / 2 * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v))
    return list(zip(ring[:-1], ring[1:], strict=True))


def _placed_mesh(words: list[str], i: int, folder, origin: np.ndarray) -> np.ndarray:
    """The edges of the mesh at word i (a file, or an analytic shape and its numbers)
    with the scale, rotz and at that follow it."""
    from lagoonviz.core.coral.keywords import MESHES
    from lagoonviz.core.coral.meshes import mesh_edges
    from lagoonviz.core.coral.statements import number

    if i >= len(words):
        return np.zeros((0, 2, 3))
    source = words[i]
    count = MESHES.get(source, 0)
    params = [float(w) for w in words[i + 1 : i + 1 + count] if number(w)]
    j = i + 1 + count
    scale, rotz, at = 1.0, 0.0, [0.0, 0.0, 0.0]
    while j < len(words):
        key = words[j]
        if key == "scale" and j + 1 < len(words) and number(words[j + 1]):
            scale, j = float(words[j + 1]), j + 2
        elif key == "rotz" and j + 1 < len(words) and number(words[j + 1]):
            rotz, j = float(words[j + 1]), j + 2
        elif key == "at" and j + 3 < len(words) and all(number(w) for w in words[j + 1 : j + 4]):
            at, j = [float(w) for w in words[j + 1 : j + 4]], j + 4
        else:
            break
    edges = mesh_edges(source, folder, params, scale, rotz, at)
    return edges + origin if len(edges) else edges


def _shell(item, folder) -> list:
    """The outline of a shell in CORAL's frame, a plate with some of its cells' lines."""
    from lagoonviz.core.coral.meshes import mesh_edges
    from lagoonviz.core.coral.statements import number

    def nums(values, count: int) -> list[float] | None:
        good = values is not None and len(values) >= count and all(map(number, values[:count]))
        return [float(v) for v in values[:count]] if good else None

    if item.variant == "plate":
        corner, size = nums(item.words[3:6], 3), nums(item.option("size"), 2)
        if corner is None or size is None:
            return []
        x0, y0, z = corner
        cells = [int(n) for n in nums(item.option("cells"), 2) or (1, 1)]
        nx, ny = (min(max(n, 1), 20) for n in cells)
        xs, ys = np.linspace(x0, x0 + size[0], nx + 1), np.linspace(y0, y0 + size[1], ny + 1)
        lines = [((x, ys[0], z), (x, ys[-1], z)) for x in xs]
        lines += [((xs[0], y, z), (xs[-1], y, z)) for y in ys]
        return [(np.asarray(a), np.asarray(b)) for a, b in lines]
    if item.variant == "cylinder":
        axis, radius = nums(item.words[3:5], 2), nums(item.option("radius"), 1)
        ends = nums(item.option("z"), 2)
        if axis is None or radius is None or ends is None:
            return []
        a, b = (np.asarray([*axis, z]) for z in ends)
        rings = [_ring(a, b, 2 * radius[0], at) for at in (a, b)]
        return rings[0] + rings[1] + [(p[0], q[0]) for p, q in zip(*rings, strict=True)][::3]
    if item.variant == "mesh" and len(item.words) > 3:
        scale, turn = (nums(item.option(key), 1) for key in ("scale", "rotz"))
        at = nums(item.option("at"), 3) or [0.0, 0.0, 0.0]
        edges = mesh_edges(
            item.words[3], folder, [], scale[0] if scale else 1.0, turn[0] if turn else 0.0, at
        )
        return list(edges)
    return []


def _cross(c: np.ndarray, size: float) -> list:
    return [(c - size * axis, c + size * axis) for axis in np.eye(3)]


def draw_parts(
    text: str, water_level: float | None = None, folder=None, size: float = 0.0
) -> tuple[dict[int, np.ndarray], tuple[float, float, float]]:
    """The segments of each item of a coral.txt (index of :meth:`Parts.items`), in
    the case's coordinates, and where the label goes; the meshes of its files
    (relative to ``folder``) and its analytic panel meshes too."""
    from lagoonviz.core.coral.parts import Parts
    from lagoonviz.core.coral.statements import number

    parts = Parts.from_text(text)
    items = parts.items()
    origin = np.array([0.0, 0.0, water_level or 0.0])
    if parts.swl is not None or parts.uses_reef3d():
        origin = np.asarray(parts._origin(), float)

    def vec(item, key):
        values = item.option(key)
        if values and len(values) >= 3 and all(number(v) for v in values[:3]):
            return np.asarray([float(v) for v in values[:3]])
        return None

    def num(item, key):
        values = item.option(key)
        return float(values[0]) if values and number(values[0]) else 0.0

    diameters: dict[str, float] = {}
    points: dict[str, np.ndarray] = {}
    for item in items:
        if item.keyword == "section" and len(item.words) > 1:
            diameters[item.name] = num(item, "D")
        elif item.keyword == "point" and len(item.words) > 4:
            w = item.words[2:5]
            if all(number(x) for x in w):
                points[item.name] = np.asarray([float(x) for x in w])

    # where each body starts beside its place in the set-up
    offsets: dict[str, np.ndarray] = {}
    joints: dict[str, np.ndarray] = {}
    for item in items:
        if item.keyword == "body" and vec(item, "offset") is not None:
            offsets[item.name] = vec(item, "offset")
        elif item.keyword == "joint" and vec(item, "point") is not None:
            joints[item.name] = vec(item, "point")
    still = np.zeros(3)

    def moved(item) -> np.ndarray:
        """The offset of the body an item is on."""
        name = item.name if item.keyword in ("body", "shape", "point_mass") else ""
        name = name or (item.option("body") or item.option("bodies") or [""])[0]
        return offsets.get(name, still)

    def end(item, key):
        values = item.option(key)
        if not values:
            return None
        if len(values) >= 4 and all(number(v) for v in values[1:4]):
            at = np.asarray([float(v) for v in values[1:4]])
            return at + offsets.get(values[0], still)
        return points.get(values[0])

    cross = min(1.0, 0.01 * size) if size > 0 else 1.0

    found: dict[int, np.ndarray] = {}
    for i, item in enumerate(items):
        k = item.keyword
        segs: list = []
        at_start = origin + moved(item)
        if k in ("member", "morison", "strip_member"):
            p1, p2 = vec(item, "p1"), vec(item, "p2")
            if p1 is not None and p2 is not None:
                a, b = at_start + p1, at_start + p2
                segs.append((a, b))
                D = num(item, "D")
                if not D and k == "member":
                    section = item.option("section")
                    D = diameters.get(section[0], 0.0) if section else 0.0
                for at in (a, b):
                    segs += _ring(a, b, D, at)
        elif k == "body":
            cog = vec(item, "cog")
            segs += _cross(at_start + (cog if cog is not None else still), cross)
        elif k in ("point", "wind_probe") and len(item.words) > 4:
            w = item.words[2:5]
            if all(number(x) for x in w):
                segs += _cross(origin + np.asarray([float(x) for x in w]), 0.5 * cross)
        elif k == "joint":
            p = vec(item, "point")
            if p is not None:
                segs += _cross(origin + p, 0.5 * cross)
        elif k in ("point_mass",):
            p = vec(item, "at")
            if p is not None:
                segs += _cross(at_start + p, 0.3 * cross)
        elif k in ("linear6", "force", "drag"):
            p = vec(item, "point")
            if p is not None:
                segs += _cross(at_start + p, 0.3 * cross)
        elif k in ("spring", "mooring", "winch", "hawser", "pto"):
            a, b = end(item, "a"), end(item, "b")
            joint = item.option("joint")
            if a is not None and b is not None:
                segs.append((origin + a, origin + b))
            elif joint and joint[0] in joints:  # (a PTO in a joint)
                segs += _cross(origin + joints[joint[0]], 0.7 * cross)
        elif k == "contact":
            a, plane = end(item, "a"), vec(item, "plane")
            plane = vec(item, "cone") if plane is None else plane
            if a is not None and plane is not None:
                on = offsets.get((item.option("b") or [""])[0], still)
                segs.append((origin + a, origin + plane + on))
        elif k in ("fender", "lifted"):
            p = vec(item, "at")
            if p is not None:
                segs += _cross(at_start + p, 0.5 * cross)
        elif k == "shell":
            segs += [(origin + a, origin + b) for a, b in _shell(item, folder)]
        elif k == "shape" and item.option("stl"):
            segs += list(_placed_mesh(item.words, item.find("stl") + 1, folder, at_start))
        elif k in ("hydro", "resistance", "seakeeping"):
            for j in range(item.first_key, len(item.words)):
                if item.words[j] == "panel":
                    segs += list(_placed_mesh(item.words, j + 1, folder, at_start))
        elif k in ("fk", "hull_slam") and item.option("mesh"):
            segs += list(_placed_mesh(item.words, item.find("mesh") + 1, folder, at_start))
        elif k == "rotor":
            hub, axis = vec(item, "hub"), vec(item, "axis")
            if hub is not None:
                c = origin + hub
                if axis is not None and np.linalg.norm(axis) > 0:
                    axis = axis / np.linalg.norm(axis)
                    segs.append((c - 5 * axis, c + 5 * axis))
                    segs += _ring(c - axis, c + axis, 2 * max(num(item, "R_hub"), 1.0), c)
                else:
                    segs += _cross(c, 2.0)
        if segs:
            found[i] = np.asarray(segs, float).reshape(-1, 2, 3)
    if not found:
        return found, tuple(origin)
    flat = np.concatenate(list(found.values())).reshape(-1, 3)
    top = flat[np.argmax(flat[:, 2])]
    return found, (float(top[0]), float(top[1]), float(top[2]) + 5.0)
