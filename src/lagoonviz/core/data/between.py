# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A frame between two outputs, for smooth films and playing: worked out, not computed by
REEF3D, so it is only drawn. Plots, values and everything read off stay with the outputs.

- **Water** (:func:`water_between`): each point of the free surface rises and falls as the
  output before and the one after say, and as fast as the water there does: REEF3D's surface
  velocity gives the rate at both, d(eta)/dt = w - u d(eta)/dx - v d(eta)/dy. The cubic
  through both heights with both rates follows a wave between outputs, where blending two
  outputs flattens its crest. Outputs further apart than about 0.4 periods of the waves
  do not say any more which way these went.
- **Bodies, stones, lines, nets** (:func:`moved_between`): each point on the smooth curve
  through the two outputs before and the two after.

What is cut anew at every output, as CFD's free surface, is cut from the volume between them
(:mod:`lagoonviz.core.data.volume_between`). An output that is no picture of the same points as
the next one (particles born) has nothing between: it stays until the next.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from lagoonviz.core.data.mesh import SurfaceMesh

#: water: with a velocity that explains less than this of how the heights change from
#: output to output (none written, or not the surface's own), the curve through four
#: outputs is taken instead
EXPLAINED = 0.6
#: and that is a guess where the heights' change from output to output changes itself by
#: more than this share of it: about five outputs a period and fewer
FAR = 1.2


def same_points(a: SurfaceMesh, b: SurfaceMesh) -> bool:
    """Two outputs show the same points, in the same order, with the same triangles."""
    if a.points.shape != b.points.shape or a.triangles.shape != b.triangles.shape:
        return False
    if a.triangles is not b.triangles and not np.array_equal(a.triangles, b.triangles):
        return False
    if (a.segments is None) != (b.segments is None):
        return False
    if a.segments is not None and not np.array_equal(a.segments, b.segments):
        return False
    ids = a.point_data.get("id"), b.point_data.get("id")
    return ids[0] is None or (ids[1] is not None and np.array_equal(*ids))


def _cubic(s: float, h: float, a, b, rate_a, rate_b):
    """The cubic from a to b in the time h with these rates at its ends, at the share s."""
    s2, s3 = s * s, s * s * s
    return (
        (2 * s3 - 3 * s2 + 1) * a
        + (s3 - 2 * s2 + s) * h * rate_a
        + (3 * s2 - 2 * s3) * b
        + (s3 - s2) * h * rate_b
    ).astype(np.float32)


def _through(a, b, before, after, t0, t1, t_before, t_after):
    """The rates at two outputs of the curve through these and the ones beside them."""
    rate = (b - a) / (t1 - t0)

    def at(other, t_other, there, t_there):
        if other is None:
            return rate
        side = (there - other) / (t_there - t_other)
        near, far = t1 - t0, abs(t_there - t_other)
        return (far * rate + near * side) / (near + far)  # (the parabola's, uneven times)

    return at(before, t_before, a, t0), at(after, t_after, b, t1)


def rising(mesh: SurfaceMesh) -> np.ndarray | None:
    """How fast a free surface rises at each point [m/s], by its own velocity."""
    velocity = mesh.point_data.get("velocity")
    if velocity is None or velocity.ndim != 2 or velocity.shape[1] != 3:
        return None
    normals = mesh.with_normals().normals
    up = np.maximum(normals[:, 2], 0.05)
    return np.nan_to_num(np.einsum("ij,ij->i", velocity, normals) / up).astype(np.float32)


def _wet(mesh: SurfaceMesh) -> np.ndarray | None:
    wet = mesh.point_data.get("wetdry")
    return None if wet is None or wet.ndim != 1 else np.nan_to_num(wet) >= 1.0


def _data(a: SurfaceMesh, b: SurfaceMesh, s: float) -> dict[str, np.ndarray]:
    """The points' values between, in a straight line; whole numbers of the nearer output."""
    out = {}
    for name, x in a.point_data.items():
        y = b.point_data.get(name)
        if y is None or y.shape != x.shape or x.dtype.kind not in "f" or y is x:
            out[name] = x if s < 0.5 or y is None or y.shape != x.shape else y
        else:
            out[name] = ((1 - s) * x + s * y).astype(x.dtype)
    return out


def water_between(
    a: SurfaceMesh,
    b: SurfaceMesh,
    s: float,
    h: float,
    others=lambda: (None, None),
    guessed=lambda: None,
) -> SurfaceMesh | None:
    """The free surface at the share ``s`` of the time ``h`` from output ``a`` to ``b``, None
    where they are not of the same points. ``others``: gives ((mesh, its time from a) before,
    the same after), for a surface without its velocity; ``guessed``: called when that is
    needed and the outputs are too far apart for it."""
    if not same_points(a, b) or not np.array_equal(a.points[:, :2], b.points[:, :2]):
        return None
    za, zb = a.points[:, 2], b.points[:, 2]
    wet = [w for w in (_wet(a), _wet(b)) if w is not None]
    both = np.logical_and.reduce(wet) if wet else np.ones(len(za), bool)
    rates = rising(a), rising(b)
    if rates[0] is not None and rates[1] is not None:
        # do they say what the heights did?
        moved = ((zb - za) / h)[both]
        left = moved - 0.5 * (rates[0] + rates[1])[both]
        moved, left = (v[np.isfinite(moved)] for v in (moved, left))
        total = float(np.nanmean(moved**2)) if len(moved) else 0.0
        if total > 0 and float(np.nanmean(left**2)) > (1 - EXPLAINED) * total:
            rates = None, None
    if rates[0] is None or rates[1] is None:
        before, after = (
            o if o is not None and same_points(a, o[0]) else (None, 0.0) for o in others()
        )
        rates = _through(
            za,
            zb,
            None if before[0] is None else before[0].points[:, 2],
            None if after[0] is None else after[0].points[:, 2],
            0.0,
            h,
            before[1],
            after[1],
        )
        if after[0] is not None:
            moved = ((zb - za) / h)[both]
            turned = ((after[0].points[:, 2] - zb) / (after[1] - h))[both] - moved
            said = np.isfinite(turned) & np.isfinite(moved)
            turned, moved = turned[said], moved[said]
            if len(moved) and np.mean(turned**2) > FAR**2 * np.mean(moved**2):
                guessed()
    z = _cubic(s, h, za, zb, *rates)
    # at the water's edge a straight line: a height on land is no wave
    z = np.where(both & np.isfinite(z), z, (1 - s) * za + s * zb).astype(np.float32)
    points = a.points.copy()
    points[:, 2] = z
    data = _data(a, b, s)
    if "eta" in data and data["eta"].shape == z.shape:  # (its level is the outputs' own)
        data["eta"] = (data["eta"] + z - ((1 - s) * za + s * zb)).astype(np.float32)
    return replace(a, points=points, point_data=data, normals=None).with_normals()


def moved_between(
    a: SurfaceMesh, b: SurfaceMesh, s: float, h: float, others=lambda: (None, None)
) -> SurfaceMesh | None:
    """A body, stones, lines or a net between two outputs (as :func:`water_between`)."""
    if not same_points(a, b):
        return None
    if a.points is b.points or np.array_equal(a.points, b.points):
        return replace(a, point_data=_data(a, b, s))
    before, after = (
        o if o is not None and o[0].points.shape == a.points.shape else (None, 0.0)
        for o in others()
    )
    rates = _through(
        a.points,
        b.points,
        None if before[0] is None else before[0].points,
        None if after[0] is None else after[0].points,
        0.0,
        h,
        before[1],
        after[1],
    )
    points = _cubic(s, h, a.points, b.points, *rates)
    # what jumps (a particle that left and came in again) does not fly through the case
    size = float(np.linalg.norm(np.ptp(a.points, axis=0)))
    jumps = np.linalg.norm(b.points - a.points, axis=1) > 0.5 * max(size, 1e-9)
    if jumps.any() and not jumps.all():
        points[jumps] = (a if s < 0.5 else b).points[jumps]
    made = replace(a, points=points, point_data=_data(a, b, s), normals=None)
    return made.with_normals() if len(a.triangles) else replace(made, normals=a.normals)
