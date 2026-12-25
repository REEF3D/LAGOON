# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Trees of the Sea and Harbour looks: spruce, birch, broadleaf and pine, each in a few shapes
and in three versions by how far off they are seen (:data:`LEVELS`).

The full ones have what one sees of a tree from close by: a trunk with its limbs, whorls of
branches with hanging twigs, leaves and needles in sprays, each a small face of its own. The
plain ones have fewer and larger sprays, the small ones a few faces, for the thousands of a
wood. Leaves are cut out of each spray when it is drawn (detail "foliage"). All stand on the
origin and are 1 high. NumPy only; colours are linear light.
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.scenery import Builder, Solids

#: the versions, from near to far
LEVELS = ("full", "plain", "small")
KINDS = ("spruce", "birch", "leaf", "pine", "bush")
#: those that turn in autumn and are bare in winter
LEAF_TREES = ("birch", "leaf")
#: shapes of each kind
SHAPES = 4
SPRUCE_GREENS = ((0.026, 0.055, 0.028), (0.031, 0.060, 0.027), (0.023, 0.049, 0.031))


# ======================================================================== parts
def _across(way: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Unit vectors across ``way``, as near to ``side`` as can be."""
    out = side - (side * way).sum(-1, keepdims=True) * way
    size = np.linalg.norm(out, axis=-1, keepdims=True)
    other = np.stack([-way[..., 1], way[..., 0], 0 * way[..., 0]], -1)
    out = np.where(size > 1e-3, out, other)
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)


def _blades(
    b: Builder, foot, tip, wide, side, colours, crown, share: float = 0.6, span=None
) -> None:
    """Many leaves or twigs at once: faces with four corners from ``foot`` to ``tip`` (n, 3),
    widest before the middle; lit as the crown is, whose outside is ``crown`` (n, 3); none
    lower or higher than ``span``."""
    foot, tip = np.asarray(foot, float), np.asarray(tip, float)
    way = tip - foot
    long = np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    across = _across(way / long, np.asarray(side, float)) * np.asarray(wide, float).reshape(-1, 1)
    middle = foot + 0.42 * way
    left, right = middle - across, middle + across
    flat = np.cross(way / long, across)
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-9)
    flat *= np.where((flat * crown).sum(1, keepdims=True) < 0, -1.0, 1.0)
    n = share * np.asarray(crown, float) + (1 - share) * flat
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    faces = np.concatenate([np.stack([foot, right, tip], 1), np.stack([foot, tip, left], 1)])
    if span is not None:
        faces[..., 2] = np.clip(faces[..., 2], *span)
    normals = np.repeat(np.concatenate([n, n])[:, None], 3, 1)
    b.add(faces, np.concatenate([colours, colours]), "foliage", normals)


def _limb(b: Builder, points, r0: float, r1: float, colour, sides: int, detail="bark") -> None:
    points = np.asarray(points, float)
    r = np.linspace(r0, r1, len(points))
    for k in range(len(points) - 1):
        b.tube(points[k], points[k + 1], r[k], colour, sides, r[k + 1], detail=detail)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ======================================================================== spruce
def _spruce(kind: int, fine: bool = True) -> Solids:
    r = np.random.default_rng(160 + kind)
    b = Builder()
    bark = (0.105, 0.075, 0.055)
    _limb(b, [(0, 0, -0.04), (0, 0, 0.3), (0, 0, 0.7), (0, 0, 0.985)], 0.016, 0.002, bark, 7)
    green = np.array(SPRUCE_GREENS[kind % 3])
    slim = r.uniform(0.85, 1.15)
    z, feet, tips, wide, side, colour, crown = 0.055, [], [], [], [], [], []
    while z < 0.965:
        reach = slim * (0.205 * (1 - z) ** 0.82 + 0.012)
        n = (8 if z < 0.75 else 6) if fine else 7
        turn = r.uniform(0, 2 * np.pi)
        for k in range(n):
            a = turn + 2 * np.pi * k / n + r.normal(0, 0.16)
            long = reach * r.uniform(0.74, 1.12)
            out = np.array([np.cos(a), np.sin(a), 0.0])
            # low branches hang and turn up at their ends, high ones rise
            drop = 0.42 * (1 - z) - 0.30 * z
            t = np.linspace(0, 1, 9 if fine else 4)
            line = out * long * t[:, None]
            line[:, 2] += z + long * (-drop * t + 0.50 * drop * t**2.6) + r.normal(0, 0.011)
            if fine and long > 0.05:
                b.tube(line[0], line[5], 0.0035 * (1.2 - z), bark, 3, 0.0012, detail="bark")
            tone = r.uniform(0.78, 1.20)
            # twigs to both sides and down, shorter to the tip; the tip itself
            at = np.r_[t[1:], t[2:], [0.72]]
            foot = np.stack([np.interp(at, t, line[:, c]) for c in range(3)], 1)
            sign = np.r_[np.ones(len(t) - 1), -np.ones(len(t) - 2), [0.0]]
            aside = np.array([-out[1], out[0], 0.0])
            size = (
                (1.0 if fine else 1.7)
                * long
                * (0.46 * (1.08 - at) ** 0.6 + 0.09)
                * r.uniform(0.8, 1.2, len(at))
            )
            size[-1] = 0.33 * long
            way = 0.75 * out + 0.72 * sign[:, None] * aside - np.array([0, 0, 0.72]) * (1.15 - z)
            way[-1] = out + (0, 0, 0.10)
            feet.append(foot)
            tips.append(foot + _unit(way) * size[:, None])
            wide.append(0.30 * size + 0.004)
            side.append(np.tile(aside * 0.7 + np.array([0, 0, 0.7]), (len(at), 1)))
            young = np.clip(at - 0.55, 0, 1)[:, None] * (0.030, 0.045, 0.010)
            colour.append(tone * (0.55 + 0.55 * at[:, None]) * green + young)
            crown.append(np.tile(_unit(out + (0, 0, 0.75)), (len(at), 1)))
        z += (0.021 + 0.012 * (1 - z)) * r.uniform(0.85, 1.15) * (1.0 if fine else 1.35)
    parts = (np.concatenate(v) for v in (feet, tips, wide, side, colour, crown))
    _blades(b, *parts)
    # what is behind the outer twigs: dark, close to the trunk
    for j, z in enumerate(np.linspace(0.05, 0.86, 9)):
        a = 2 * np.pi * (np.arange(6) + 0.5 * (j % 2)) / 6
        out = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        reach = 0.62 * slim * (0.205 * (1 - z) ** 0.82 + 0.012)
        foot, tip = out * 0.004 + (0, 0, z + 0.10), out * reach + (0, 0, z - 0.02)
        aside = np.stack([-out[:, 1], out[:, 0], 0 * a], 1)
        dark = np.tile(0.42 * green, (6, 1))
        _blades(b, foot, tip, np.full(6, 0.55 * reach), aside, dark, _unit(out + (0, 0, 0.4)))
    top = np.array([0, 0, 0.965])
    _blades(
        b,
        [top] * 3,
        [top + (0.004 * k, 0, 0.035) for k in (-1, 0, 1)],
        [0.0025] * 3,
        [(1, 0, 0), (0, 1, 0), (1, 1, 0)],
        np.tile(1.5 * green, (3, 1)),
        np.tile((0, 0, 1.0), (3, 1)),
    )
    return b.solids()


# ======================================================================== leaf trees
def _leafy(kind: int, birch: bool, fine: bool = True) -> Solids:
    r = np.random.default_rng((180 if birch else 200) + kind)
    b = Builder()
    bark = np.array((0.56, 0.55, 0.51) if birch else (0.120, 0.095, 0.070))
    detail = "birch" if birch else "bark"
    lean = r.normal(0, 0.03, 2)
    # the trunk, and limbs that leave it all round
    levels = np.linspace(-0.04, 0.86 if birch else 0.62, 7)
    sway = np.stack([lean[0] * levels + 0.012 * np.sin(5 * levels + kind),
                     lean[1] * levels + 0.012 * np.cos(4 * levels + kind), levels], 1)  # fmt: skip
    _limb(b, sway, 0.017 if birch else 0.026, 0.004, bark, 8, detail)
    ends = []
    count = 26 if birch else 20
    for k in range(count):
        z = (0.26 + 0.60 * (k + r.uniform(0, 1)) / count) if birch else 0.20 + 0.42 * k / count
        at = np.array([np.interp(z, levels, sway[:, c]) for c in range(3)])
        a = 2.4 * k + r.normal(0, 0.3)
        out = np.array([np.cos(a), np.sin(a), 0.0])
        if birch:
            long = (
                0.27
                * np.sin(np.pi * np.clip((z - 0.10) / 0.92, 0, 1)) ** 0.8
                * r.uniform(0.7, 1.15)
            )
            rise = 0.95
        else:
            long = r.uniform(0.26, 0.42) * (1.05 - 0.4 * (z - 0.2))
            rise = r.uniform(0.45, 1.5)
        t = np.linspace(0, 1, 5)[:, None]
        line = at + long * t * _unit(out + (0, 0, rise))
        line[:, 2] -= (0.30 if birch else 0.10) * long * t[:, 0] ** 2.2
        _limb(
            b,
            line,
            0.0062 if birch else 0.0095,
            0.0014,
            bark * (0.6 if birch else 1.0),
            4 if fine else 3,
        )
        for share in (0.45, 0.65, 0.85, 1.0) if fine else (0.55, 0.95):
            for _ in range(2):
                p = np.array([np.interp(share, t[:, 0], line[:, c]) for c in range(3)])
                q = p + np.clip(r.normal(0, 0.30, 3), -0.5, 0.5) * long * (1, 1, 0.6)
                ends.append(q)
                if fine and r.random() < 0.6:
                    b.tube(p, q, 0.0016, bark * 0.5, 3, 0.0006, detail="bark")
    # the top, and the inside of the crown
    middle = np.array([*sway[-1, :2], 0.90 if birch else 0.66])
    for _ in range((14 if birch else 40) if fine else (6 if birch else 16)):
        way = _unit(r.normal(0, 1, 3)) * r.random() ** 0.4
        ends.append(middle + way * ((0.045, 0.045, 0.07) if birch else 0.24))
    ends = np.array(ends)
    # leaves in clouds round the ends of the twigs
    each = (16 if birch else 20) if fine else 7
    cloud = (0.050 if birch else 0.060) * (1.0 if fine else 1.35)
    n = len(ends) * each
    middle = np.repeat(ends, each, 0)
    offset = r.normal(0, 1, (n, 3))
    offset = (
        offset / np.linalg.norm(offset, axis=1, keepdims=True) * r.random((n, 1)) ** 0.45 * cloud
    )
    foot = middle + offset * (1.0, 1.0, 1.35 if birch else 0.8)
    if birch:  # birch twigs hang
        foot[:, 2] -= 0.030 * r.random(n)
    size = r.uniform(0.030, 0.052, n) * (1.0 if birch else 1.15) * (1.0 if fine else 1.9)
    way = _unit(r.normal(0, 1, (n, 3)) + (0, 0, -0.7 if birch else -0.15))
    heart = np.array([*np.mean(ends[:, :2], 0), 0.50])
    outward = _unit(
        0.75 * _unit((foot - heart) * (1, 1, 0.8)) + 0.55 * _unit(offset) + (0, 0, 0.15)
    )
    fresh = [
        (0.120, 0.185, 0.035),
        (0.135, 0.190, 0.045),
        (0.105, 0.170, 0.040),
        (0.150, 0.185, 0.040),
    ]
    deep = [
        (0.060, 0.110, 0.028),
        (0.075, 0.125, 0.032),
        (0.050, 0.095, 0.030),
        (0.085, 0.120, 0.030),
    ]
    green = np.array((fresh if birch else deep)[kind % 4])
    # darker inside, where little light comes, each cloud with a tone of its own
    depth = np.linalg.norm((foot - heart) * (1, 1, 0.75), axis=1)
    inside = np.clip(depth / np.quantile(depth, 0.85), 0.25, 1.1)
    tone = np.repeat(r.uniform(0.80, 1.18, len(ends)), each) * r.uniform(0.75, 1.25, n)
    colours = green * (tone * (0.35 + 0.72 * inside))[:, None]
    _blades(
        b,
        foot,
        foot + way * size[:, None],
        0.45 * size,
        r.normal(0, 1, (n, 3)),
        colours,
        outward,
        0.72,
    )
    return b.solids()


# ======================================================================== pine
def _pine(kind: int, fine: bool = True) -> Solids:
    r = np.random.default_rng(220 + kind)
    b = Builder()
    lean = r.uniform(0.08, 0.24)
    low, high = np.array((0.105, 0.080, 0.062)), np.array((0.260, 0.120, 0.055))  # red above
    z = np.linspace(-0.05, 0.90, 8)

    def trunk(v):
        v = np.asarray(v, float)
        return np.stack([lean * np.maximum(v, 0) ** 1.6 + 0.012 * np.sin(9 * v + kind),
                         0.014 * np.cos(7 * v + kind), v], -1)  # fmt: skip

    p = trunk(z)
    for k in range(7):
        c = low + (high - low) * np.clip((z[k] - 0.25) / 0.4, 0, 1)
        b.tube(
            p[k],
            p[k + 1],
            0.027 * (1 - 0.115 * k),
            c,
            8,
            0.027 * (1 - 0.115 * (k + 1)),
            detail="bark",
        )
    ends = []
    count = 17
    for k in range(count):
        v = 0.40 + 0.50 * (k + r.uniform(0.1, 0.9)) / count
        a = 2.4 * k + r.normal(0, 0.3)
        out = np.array([np.cos(a) + 0.35, np.sin(a), 0.0])  # (the wind's side is thinner)
        long = (0.30 * (1.12 - v) + 0.07) * np.linalg.norm(out) * r.uniform(0.8, 1.15)
        t = np.linspace(0, 1, 5)[:, None]
        line = trunk(v) + long * t * _unit(out + (0, 0, 0.22 + 0.5 * v))
        line[:, 2] += 0.05 * long * np.sin(6 * t[:, 0] + k)
        _limb(b, line, 0.0085 * (1.25 - v), 0.002, high * 0.8, 4)
        for share in (0.55, 0.78, 1.0):
            q = np.array([np.interp(share, t[:, 0], line[:, c]) for c in range(3)])
            for _ in range((3 if share < 1 else 4) if fine else 1):
                ends.append(q + r.normal(0, 0.24 * long, 3) * (1, 1, 0.30) + (0, 0, 0.008))
    ends.append(trunk(0.93))
    ends = np.array(ends)
    # bunches of needles, each a brush that opens upwards
    each = 26 if fine else 11
    n = len(ends) * each
    middle = np.repeat(ends, each, 0)
    way = _unit(r.normal(0, 1, (n, 3)) * (1, 1, 0.55) + (0, 0, 0.42))
    size = r.uniform(0.024, 0.040, n) * (1.0 if fine else 2.1)
    green = np.array(
        [(0.040, 0.070, 0.034), (0.046, 0.076, 0.032), (0.036, 0.064, 0.038)][kind % 3]
    )
    tone = np.repeat(r.uniform(0.80, 1.20, len(ends)), each) * r.uniform(0.75, 1.25, n)
    lit = 0.62 + 0.50 * np.clip(way[:, 2], 0, 1)
    colours = green * (tone * lit)[:, None]
    foot = middle + way * 0.004 + r.normal(0, 0.006, (n, 3))
    outward = _unit(0.7 * way + (0, 0, 0.55))
    wide, side = 0.0046 + (0.06 if fine else 0.16) * size, r.normal(0, 1, (n, 3))
    _blades(b, foot, foot + way * size[:, None], wide, side, colours, outward, 0.75)
    return b.solids()


# ======================================================================== bushes
def _bush(kind: int, level: str) -> Solids:
    """A juniper (even) or a willow (odd), 1 high and as wide: many stems from the ground."""
    r = np.random.default_rng(260 + kind)
    b = Builder()
    juniper = kind % 2 == 0
    stems, each, size = {
        "full": (34, 34, 0.20),
        "plain": (18, 12, 0.36),
        "small": (9, 3, 0.75),
    }[level]
    a, out = r.uniform(0, 2 * np.pi, stems), r.random(stems) ** 0.6
    tips = np.stack([0.55 * out * np.cos(a), 0.55 * out * np.sin(a), 1.02 - 0.62 * out**2], 1)
    tips *= r.uniform(0.72, 1.08, (stems, 1))
    roots = tips * (0.25, 0.25, 0.0)
    if level == "full":
        for root, tip in zip(roots, tips, strict=True):
            b.tube(root, tip, 0.012, (0.10, 0.075, 0.055), 3, 0.004, detail="bark")
    share = r.uniform(0.12, 1.0, (stems, each, 1))
    foot = (roots[:, None] + (tips - roots)[:, None] * share).reshape(-1, 3)
    foot = foot + r.normal(0, 0.05, foot.shape)
    lean = np.repeat(_unit(tips - roots), each, 0)
    way = _unit((0.9 if juniper else 0.35) * lean + 0.55 * r.normal(0, 1, foot.shape))
    long = size * r.uniform(0.7, 1.25, len(foot))
    green = np.array((0.050, 0.078, 0.040) if juniper else (0.092, 0.118, 0.052))
    tone = np.repeat(r.uniform(0.8, 1.2, stems), each) * (0.35 + 0.75 * share.reshape(-1))
    wide = (0.22 if juniper else 0.40) * long * (1.5 if level == "small" else 1.0)
    crown = _unit(foot * (1, 1, 0.6) + (0, 0, 0.35))
    side = r.normal(0, 1, foot.shape)
    tip = foot + way * long[:, None]
    # (none far out of the bush or into the ground)
    tip[:, :2] /= np.maximum(np.hypot(tip[:, 0], tip[:, 1]) / 0.85, 1.0)[:, None]
    tip[:, 2] = np.where(tip[:, 2] > 0.9, 0.9 + 0.25 * (tip[:, 2] - 0.9), tip[:, 2])
    foot[:, 2], tip[:, 2] = np.maximum(foot[:, 2], 0.0), np.maximum(tip[:, 2], -0.05)
    _blades(b, foot, tip, wide, side, green * tone[:, None], crown, 0.75, (-0.08, 1.1))
    return b.solids()


# ======================================================================== far off
def _small(kind: int, what: str) -> Solids:
    """A few faces in the shape and colours of a tree."""
    r = np.random.default_rng(240 + kind)
    b = Builder()
    if what == "spruce":
        green = np.array(SPRUCE_GREENS[kind % 3])
        for low, wide, top in ((0.05, 0.175, 0.52), (0.26, 0.135, 0.74), (0.50, 0.088, 1.0)):
            _skirt(b, r, low, wide, top, 0.85 * green)
        return b.solids()
    # a lump of rings with six corners, lower or higher on its trunk by the kind of tree
    low, high, wide, green = {
        "birch": (0.22, 1.0, 0.185, (0.105, 0.155, 0.036)),
        "leaf": (0.20, 0.97, 0.300, (0.058, 0.100, 0.028)),
        "pine": (0.45, 0.98, 0.240, (0.037, 0.063, 0.031)),
    }[what]
    sides = 6
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)[None] + 0.5 * np.arange(4)[:, None]
    w = (
        wide
        * np.array([[0.15], [0.95], [0.82], [0.42 if what == "leaf" else 0.2]])
        * r.uniform(0.80, 1.18, (4, sides))
    )
    z = low + (high - low) * np.array([[0.0], [0.24], [0.68], [0.94]])
    z = z + r.uniform(-0.03, 0.03, (4, sides))
    p = np.stack([w * np.cos(a), w * np.sin(a), z], -1)
    n = _unit((p - (0, 0, 0.5 * (low + high))) / (wide, wide, 0.5 * (high - low)))
    for k in range(3):
        faces, light = (
            np.concatenate(
                [
                    np.stack([v[k], np.roll(v[k], -1, 0), np.roll(v[k + 1], -1, 0)], 1),
                    np.stack([v[k], np.roll(v[k + 1], -1, 0), v[k + 1]], 1),
                ]
            )
            for v in (p, n)
        )
        tone = (0.55, 0.85, 1.05)[k] * r.uniform(0.85, 1.12, (len(faces), 1))
        b.add(faces, tone * np.array(green), "foliage", light)
    top = np.tile((0, 0, high), (sides, 1))
    b.add(
        np.stack([p[3], np.roll(p[3], -1, 0), top], 1),
        1.08 * np.array(green),
        "foliage",
        np.stack([n[3], np.roll(n[3], -1, 0), np.tile((0, 0, 1.0), (sides, 1))], 1),
    )
    bark = {"birch": (0.50, 0.49, 0.46), "leaf": (0.10, 0.08, 0.06), "pine": (0.20, 0.10, 0.05)}
    b.tube((0, 0, -0.03), (0, 0, low + 0.08), 0.014, bark[what], 3, 0.012, detail="bark")
    return b.solids()


def _skirt(b: Builder, r, low: float, wide: float, top: float, colour, sides: int = 7) -> None:
    """A ragged cone of hanging branches."""
    a = np.linspace(0, 2 * np.pi, sides + 1) + r.uniform(0, 6)
    w = wide * np.r_[r.uniform(0.72, 1.22, sides), 0]
    down = low + np.r_[r.uniform(-0.035, 0.035, sides), 0]
    w[-1], down[-1] = w[0], down[0]
    rim = np.stack([w * np.cos(a), w * np.sin(a), down], 1)
    n = _unit(np.stack([np.cos(a), np.sin(a), np.full(len(a), 0.6)], 1))
    peak, up = np.tile((0, 0, top), (sides, 1)), np.tile((0, 0, 1.0), (sides, 1))
    tone = r.uniform(0.8, 1.15, (sides, 1))
    b.add(
        np.stack([rim[:-1], rim[1:], peak], 1),
        tone * colour,
        "foliage",
        np.stack([n[:-1], n[1:], up], 1),
    )


def tree(what: str, kind: int = 0, level: str = "full") -> Solids:
    """One of :data:`KINDS` in a shape and a version (:data:`LEVELS`)."""
    if what == "bush":
        return _bush(kind, level)
    if level == "small":
        return _small(kind, what)
    fine = level == "full"
    if what == "spruce":
        return _spruce(kind, fine)
    return _pine(kind, fine) if what == "pine" else _leafy(kind, what == "birch", fine)


def mixed(planted: np.ndarray, north: bool) -> tuple[np.ndarray, np.ndarray]:
    """(trees, kinds) of a wood: ``planted`` (n, 5: x, y, z, height, turn), and which of
    :data:`KINDS` each is. In the ``north`` spruces, with birches in groups and a few pines,
    elsewhere leaf trees with some birches."""
    from lagoonviz.core.mountains import noise

    share = np.modf(np.abs(planted[:, 4]) * 53.7)[0]
    group = share + 0.30 * noise(planted[:, 0], planted[:, 1], 70.0, 91)
    birch = group < (0.10 if north else 0.14)
    what = np.where(birch, 1, 0 if north else 2)
    if north:
        what = np.where(~birch & (share > 0.94), 3, what)
    out = np.array(planted, np.float32)
    out[:, 3] *= np.array([1.0, 0.74, 1.0, 0.80])[what]
    return out, what
