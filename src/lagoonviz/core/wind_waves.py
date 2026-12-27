# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The short waves of the wind on a run's sea, with real heights: too short for its grid,
drawn on top of its results in the Sea and Harbour looks. NumPy only.

:class:`WindWaves` has them on a square tile that repeats: a JONSWAP sea of a significant
height, travelling along x, with the speeds of deep water. :func:`exposure` says where they
reach: as much less of them behind a breakwater or a headland as the run's own waves are lower
there. The runs do not know of them: no loads, no overtopping, no sheltering of their own.
"""

from __future__ import annotations

import math

import numpy as np

G = 9.81
#: how steep a wind sea is: its significant height over the length of its peak
STEEP = 0.045
#: the tile: texels across, and lengths of the peak across
TEXELS, LENGTHS = 512, 14.0
#: between two pictures the peak moves on by no more than this share of its period
BEAT = 0.12
#: waves of the run lower than this share of the wind's say nothing about shelter
TOO_LOW = 0.25
#: exposure from the run's waves, as a share of those of the open part: none below the first,
#: all above the first and the second together; and at least so much
SHELTERED, OPEN, LEAST = 0.12, 0.50, 0.10


def peak_length(height: float) -> float:
    """The length [m] of the peak of a wind sea with this significant height."""
    return max(float(height), 1e-6) / STEEP


def own_time(time: float, interval: float | None, height: float) -> float:
    """The waves' own time: in films that run so fast that they would jump from picture to
    picture they go slower, by a fixed factor, so that a time has one picture."""
    most = BEAT * math.sqrt(2.0 * math.pi * peak_length(height) / G)
    if interval is None or not interval > most:
        return float(time)
    return float(time) * most / float(interval)


class WindWaves:
    """A wind sea of a significant ``height`` [m] on a tile of :attr:`size` metres."""

    def __init__(self, height: float, texels: int = TEXELS, seed: int = 8) -> None:
        self.height, self.texels = float(height), int(texels)
        self.length = peak_length(height)
        self.size = LENGTHS * self.length
        i = np.fft.fftfreq(self.texels, 1.0 / self.texels)
        kx, ky = np.meshgrid(i, i)
        n = np.hypot(kx, ky)
        k = 2.0 * np.pi * np.maximum(n, 1e-9) / self.size
        peak = 2.0 * np.pi / self.length
        r = np.sqrt(k / peak)  # (frequency over that of the peak, in deep water)
        wide = np.where(r <= 1.0, 0.07, 0.09)
        spectrum = np.exp(-1.25 / np.maximum(r, 1e-3) ** 4) * 3.3 ** np.exp(
            -((r - 1.0) ** 2) / (2.0 * wide**2)
        )
        along = np.divide(kx, n, out=np.zeros_like(n), where=n > 0)
        spectrum = spectrum * np.where(along > 0, along, 0.0) ** 4 / k**4
        # (nothing shorter than four texels: the ripples have those)
        spectrum *= (n > 0.5) * (n < 0.25 * self.texels)
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=n.shape) + 1j * rng.normal(size=n.shape)
        self._waves = noise * np.sqrt(spectrum)
        variance = 0.5 * float((np.abs(self._waves) ** 2).sum())
        self._waves *= 0.25 * self.height / math.sqrt(max(variance, 1e-300))
        self._omega = np.sqrt(G * k)
        self._peak = peak
        #: the root mean square of their slope
        self.slope = math.sqrt(0.5 * float((np.abs(self._waves * k) ** 2).sum()))

    def at(self, time: float) -> np.ndarray:
        """(n, n, 4) float32, rows along y: height [m], slope in x and in y, and the sum of
        the slopes' squares. Crests are sharper than troughs (Stokes)."""
        waves = self._waves * np.exp(-1j * np.mod(self._omega * time, 2.0 * np.pi))
        z = (np.fft.ifft2(waves) * self.texels**2).real
        z = z + 0.5 * self._peak * (z * z - (0.25 * self.height) ** 2)
        step = 2.0 * self.size / self.texels
        out = np.empty((self.texels, self.texels, 4), np.float32)
        out[..., 0] = z
        out[..., 1] = (np.roll(z, -1, axis=1) - np.roll(z, 1, axis=1)) / step
        out[..., 2] = (np.roll(z, -1, axis=0) - np.roll(z, 1, axis=0)) / step
        out[..., 3] = out[..., 1] ** 2 + out[..., 2] ** 2
        return out


def exposure(levels, cell: float, height: float) -> np.ndarray:
    """(rows, columns) how much of wind waves of ``height`` gets to a place, 0 to 1, from the
    run's water ``levels`` (outputs, rows, columns; NaN: dry) on cells of ``cell`` metres:
    where the run's own waves are lower than in its open part, the wind's are, too."""
    from scipy.ndimage import gaussian_filter

    levels = np.asarray(levels, np.float32)
    wet = np.isfinite(levels)
    count = wet.sum(axis=0)
    filled = np.where(wet, levels, 0.0)
    mean = filled.sum(axis=0) / np.maximum(count, 1)
    spread = np.sqrt(np.where(wet, (levels - mean) ** 2, 0.0).sum(axis=0) / np.maximum(count, 1))
    known = count > 0.5 * len(levels)
    if len(levels) < 3 or not known.any():
        return np.ones(levels.shape[1:], np.float32)
    open_ = float(np.quantile(spread[known], 0.9))
    if 4.0 * open_ < TOO_LOW * height:  # (a calm, a tide: nothing is said about waves)
        return np.ones(levels.shape[1:], np.float32)
    # smooth over a good part of a wind wave: no patches
    wide = max(0.5 * peak_length(height) / cell, 1.0)
    much = gaussian_filter(np.where(known, spread / open_, 0.0), wide, mode="nearest")
    much /= np.maximum(gaussian_filter(known.astype(np.float32), wide, mode="nearest"), 0.05)
    return np.clip((much - SHELTERED) / OPEN, LEAST, 1.0).astype(np.float32)
