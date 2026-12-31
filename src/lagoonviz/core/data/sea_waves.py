# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The waves REEF3D's wave theory generates, at any place: the sea around a domain.

A run with an irregular sea writes the components it is made of (amplitude, frequency, phase
and, for a short-crested sea, direction) into ``REEF3D_Log-Wave``. Added up again they give
the undisturbed sea outside the domain too, at the same time as inside:

    waves = sea_waves(case_folder)          # None: no such file
    sea = Sea(waves, places)                # (n, 2) places, prepared once
    eta, slope_x, slope_y = sea.at(time)    # (3, n)

First order, as the generation of the run (B 92 31): what the run computes in the domain, it
does not have. NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FOLDER = "REEF3D_Log-Wave"
#: the components (with directions, without) as REEF3D names their files
FILES = ("REEF3D_wave-components-2d.dat", "REEF3D_wave-components.dat")
#: at most so many components, those with the most energy
MOST = 360


@dataclass(frozen=True)
class SeaWaves:
    """The components of an irregular sea: amplitudes [m], frequencies [rad/s], phases, wave
    numbers in x and y [1/m]; ``ramp``: they grow over so long at the start [s]."""

    amplitude: np.ndarray
    omega: np.ndarray
    phase: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    ramp: float = 0.0

    @property
    def k(self) -> np.ndarray:
        return np.hypot(self.kx, self.ky)

    @property
    def height(self) -> float:
        """The significant wave height [m]."""
        return 4.0 * float(np.sqrt(0.5 * np.sum(self.amplitude**2)))


def wave_number(omega, depth: float) -> np.ndarray:
    """k [1/m] of omega^2 = g k tanh(k d)."""
    omega = np.asarray(omega, np.float64)
    k = np.maximum(omega**2 / 9.81, omega / np.sqrt(9.81 * depth))
    for _ in range(30):
        t = np.tanh(k * depth)
        k = k - (9.81 * k * t - omega**2) / (9.81 * (t + k * depth * (1.0 - t * t)))
    return k


def _keys(folder: Path) -> dict[str, list[float]]:
    """The control keys of ``ctrl.txt``, each with its numbers (the last of a key counts)."""
    keys: dict[str, list[float]] = {}
    for line in (folder / "ctrl.txt").read_text(errors="replace").splitlines():
        words = line.split("//")[0].split()
        if len(words) < 3 or not words[1].isdigit():
            continue
        try:
            keys[f"{words[0]} {int(words[1])}"] = [float(w) for w in words[2:]]
        except ValueError:
            continue
    return keys


def makes_waves(folder: str | Path) -> bool:
    """Whether a case's own control keys have waves come in, as they do at its low x."""
    try:
        keys = _keys(Path(folder))
    except OSError:
        return False
    return keys.get("B 90", [0])[0] > 0 or keys.get("B 98", [0])[0] > 1


def sea_waves(folder: str | Path) -> SeaWaves | None:
    """The components of a case's irregular sea; None where it has none that are known."""
    folder = Path(folder)
    try:
        keys = _keys(folder)
        file = next((f for f in (folder / FOLDER / n for n in FILES) if f.is_file()), None)
        if file is None or keys.get("B 92", [0])[0] != 31:
            return None
        spread = keys.get("B 130", [0])[0] > 0
        if spread != (file.name == FILES[0]):
            return None
        table = np.loadtxt(file, comments="#", ndmin=2)
        depth = keys["F 60"][0]
    except (OSError, KeyError, ValueError, IndexError):
        return None
    if table.shape[1] < (4 if spread else 3) or not len(table) or not depth > 0:
        return None
    a, omega, phase = table[:, 0], table[:, 1], table[:, 2]
    turn = keys.get("B 105", [0.0, 0.0, 0.0])
    way = table[:, 3] if spread else np.zeros(len(table))
    way = way + np.radians(turn[0])
    keep = np.sort(np.argsort(-a)[:MOST])
    # what is left out goes to those kept: the sea stays as high
    a = a[keep] * np.sqrt(np.sum(a**2) / max(np.sum(a[keep] ** 2), 1e-30))
    k = wave_number(omega[keep], depth)
    kx, ky = k * np.cos(way[keep]), k * np.sin(way[keep])
    phase = phase[keep]
    if len(turn) >= 3:
        phase = phase + kx * turn[1] + ky * turn[2]
    ramp = keys.get("B 102", [0.0])[0] if keys.get("B 101", [0])[0] == 2 else 0.0
    return SeaWaves(a, omega[keep], phase, kx, ky, ramp)


class Sea:
    """The sea of some components at fixed places, for one time after the other: what
    depends on the place is worked out once."""

    def __init__(self, waves: SeaWaves, places: np.ndarray, spacing=None) -> None:
        """``places`` (n, 2); ``spacing`` (n,): how far apart they lie, waves too short to
        show on them are left out."""
        xy = np.asarray(places, np.float64)
        self.waves = waves
        way = np.outer(xy[:, 0], waves.kx) + np.outer(xy[:, 1], waves.ky)
        weight = 1.0
        if spacing is not None:
            cells = 2.0 * np.pi / np.outer(np.asarray(spacing, float), np.maximum(waves.k, 1e-9))
            t = np.clip((cells - 2.5) / 3.0, 0.0, 1.0)
            weight = t * t * (3.0 - 2.0 * t)
        self._cos = (np.cos(way) * weight).astype(np.float32)
        self._sin = (np.sin(way) * weight).astype(np.float32)

    def at(self, time: float) -> np.ndarray:
        """(3, n): the surface over the still water level and its slopes in x and y."""
        w = self.waves
        a = w.amplitude
        if 0.0 <= time < w.ramp:
            share = time / w.ramp
            a = a * (share - np.sin(np.pi * share) / np.pi)
        # cos(k x - T) = cos(k x) cos T + sin(k x) sin T, and its slopes -k sin(k x - T)
        turned = w.omega * time + w.phase
        c, s = a * np.cos(turned), a * np.sin(turned)
        with_cos = np.stack([c, w.kx * s, w.ky * s], 1).astype(np.float32)
        with_sin = np.stack([s, -w.kx * c, -w.ky * c], 1).astype(np.float32)
        return (self._cos @ with_cos + self._sin @ with_sin).T
