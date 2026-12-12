# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The first bending frequencies of a monopile turbine at once, from a beam model of
the builder's description (no CORAL needed; no Qt).

Euler-Bernoulli beam elements in the fore-aft plane along the pile and the tower,
with consistent mass; the water that moves with the pile below the still water
(added mass Ca rho pi D^2/4 and, when flooded, the water inside); the transition
piece; the RNA as a rigid body on the tower's top (its mass and inertia at the
centre of mass above the top); the softening by gravity (the weight above each
element as axial force, P-delta, and the RNA's weight at its height); the
foundation clamped at the seabed or the soil's initial lateral stiffness along
the embedded pile (linear springs; sand: k times the depth; clay: the secant of
Matlock's curve to 0.01 y50, as CORAL). The same structure in CORAL (``static``
then ``modes``) gives the same first frequency within a few percent; :mod:`.run`
runs that check.

    found = estimate(model)
    found.frequencies[:2]       # Hz, first and second fore-aft mode
    found.z, found.shapes[0]    # the first mode along the structure (largest 1)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from lagoonviz.core.coral.monopile import GRAVITY, RHO_WATER, Monopile, interpolate


@dataclass
class Estimate:
    #: Hz, the first modes in the fore-aft plane (the side-to-side ones are alike)
    frequencies: list[float] = field(default_factory=list)
    #: the nodes' heights (m, CORAL's z) and each mode's deflection there (largest 1)
    z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    shapes: list[np.ndarray] = field(default_factory=list)
    masses: dict[str, float] = field(default_factory=dict)


def _nodes(model: Monopile) -> tuple[np.ndarray, list]:
    """The nodes' heights and per element (part, station at its middle)."""
    zs = []
    mids = []
    for part, a, b in model.segments():
        n = max(1, math.ceil((b.z - a.z) / max(model.element, 0.1) - 1e-9))
        local = np.linspace(a.z, b.z, n + 1)
        if not zs:
            zs.append(local[0])
        for z0, z1 in zip(local[:-1], local[1:], strict=True):
            zs.append(z1)
            mids.append((part, interpolate(a, b, 0.5 * (z0 + z1))))
    return np.asarray(zs), mids


def _soil_k(model: Monopile, z: float, D: float) -> float:
    """The soil's lateral stiffness per metre of pile (N/m2) at height z."""
    f = model.foundation
    depth = model.seabed - z
    if depth <= 0:
        return 0.0
    if f.kind == "linear":
        return f.kh
    if f.kind == "sand":
        return f.k * depth
    if f.kind == "clay":
        L = max(model.embedded, 1e-6)
        su = f.su + (f.su_bottom - f.su) * min(depth / L, 1.0)
        pu = min(3 * su + f.gamma * depth + 0.5 * su * depth / D, 9 * su) * D
        y50 = 2.5 * f.eps50 * D
        # Matlock's p/pu = 0.5 (y/y50)^(1/3) has no initial slope: CORAL's secant to 0.01 y50
        return 0.5 * 0.01 ** (1 / 3) * pu / (0.01 * y50)
    return 0.0


def estimate(model: Monopile, modes: int = 3) -> Estimate:
    """The first ``modes`` fore-aft frequencies of the model (module doc)."""
    from scipy.linalg import eigh

    z, mids = _nodes(model)
    nn = len(z)
    if nn < 2:
        return Estimate(masses=model.masses())
    nd = 2 * nn
    K = np.zeros((nd, nd))
    M = np.zeros((nd, nd))
    g = GRAVITY
    # mass per length of each element (structure, and with the water that moves along)
    lengths = np.diff(z)
    m_struct = np.zeros(len(mids))
    m_all = np.zeros(len(mids))
    EI = np.zeros(len(mids))
    soil = np.zeros(len(mids))
    for e, (part, s) in enumerate(mids):
        p = model.section(s, part)
        m_struct[e] = p["m"]
        EI[e] = p["EI"]
        zc = 0.5 * (z[e] + z[e + 1])
        water = 0.0
        if model.seabed < zc < 0 and part == "pile":
            D = s.D
            water = model.loads.Ca * RHO_WATER * math.pi * D**2 / 4
            if model.loads.flooded and p["Di"] > 0:
                water += RHO_WATER * math.pi * p["Di"] ** 2 / 4
        m_all[e] = m_struct[e] + water
        soil[e] = _soil_k(model, zc, s.D or 1.0) if part == "pile" else 0.0
    # the weight above each element (structure, transition piece, RNA): compression
    weight_elem = m_struct * lengths * g
    top_weight = model.rna_lumped().mass * g
    tp_index = None
    pile_top = model.pile_top
    for i in range(nn):
        if abs(z[i] - pile_top) < 1e-6:
            tp_index = i
    above = np.zeros(len(mids))
    running = top_weight
    for e in range(len(mids) - 1, -1, -1):
        if tp_index is not None and e + 1 == tp_index:
            running += model.tp_mass * g
        above[e] = running + 0.5 * weight_elem[e]
        running += weight_elem[e]
    for e in range(len(mids)):
        L = lengths[e]
        k = (
            EI[e]
            / L**3
            * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, 2 * L * L, -6 * L, 4 * L * L],
                ]
            )
        )
        T = -above[e]  # compression
        kg = (
            T
            / (30 * L)
            * np.array(
                [
                    [36, 3 * L, -36, 3 * L],
                    [3 * L, 4 * L * L, -3 * L, -L * L],
                    [-36, -3 * L, 36, -3 * L],
                    [3 * L, -L * L, -3 * L, 4 * L * L],
                ]
            )
        )
        m = (
            m_all[e]
            * L
            / 420
            * np.array(
                [
                    [156, 22 * L, 54, -13 * L],
                    [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                    [54, 13 * L, 156, -22 * L],
                    [-13 * L, -3 * L * L, -22 * L, 4 * L * L],
                ]
            )
        )
        idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(idx, idx)] += k + kg
        M[np.ix_(idx, idx)] += m
        if soil[e] > 0:
            K[2 * e, 2 * e] += 0.5 * soil[e] * L
            K[2 * e + 2, 2 * e + 2] += 0.5 * soil[e] * L
    if tp_index is not None and model.tp_mass > 0:
        M[2 * tp_index, 2 * tp_index] += model.tp_mass
    r = model.rna_lumped()
    if r.mass > 0:
        t = nd - 2
        M[t, t] += r.mass
        M[t, t + 1] += r.mass * r.dz
        M[t + 1, t] += r.mass * r.dz
        M[t + 1, t + 1] += r.mass * r.dz**2 + r.Iyy
        K[t + 1, t + 1] -= r.mass * g * r.dz
    free = np.arange(nd)
    if model.foundation.kind == "clamped":
        free = free[2:]
    try:
        values, vectors = eigh(K[np.ix_(free, free)], M[np.ix_(free, free)])
    except (np.linalg.LinAlgError, ValueError):
        return Estimate(masses=model.masses())
    keep = values > 1e-8
    values, vectors = values[keep], vectors[:, keep]
    freqs = list(np.sqrt(values[:modes]) / (2 * math.pi))
    shapes = []
    for j in range(min(modes, vectors.shape[1])):
        full = np.zeros(nd)
        full[free] = vectors[:, j]
        u = full[0::2]
        u = u / (u[np.argmax(np.abs(u))] or 1.0)
        shapes.append(u)
    return Estimate([float(f) for f in freqs], z, shapes, model.masses())
