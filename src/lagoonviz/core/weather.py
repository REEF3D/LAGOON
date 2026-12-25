# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The weather of the Sea and Harbour looks: rain, mist, storm and the season, from the
look's options and its sky. Drawn, not the run's: REEF3D does not know of it.

:func:`fall` has the drops or flakes round a camera at a time of the run: each keeps its
place in the air, so a camera moves through them and a time has one picture. NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: where to the wind blows, as the clouds go
WIND = (0.96, 0.28)
#: what a sky brings by itself: (rain, mist, storm), each 0 to 1
SKY_BRINGS = {"storm": (0.65, 0.45, 1.0)}
#: how far one sees [m] (to 1/e) in the thinnest mist and in the thickest
CLEAR, THICK = 9000.0, 180.0

#: drops round the camera at full rain: (half the width of their box [m], how many)
SHELLS = ((6.0, 1500), (20.0, 5000), (60.0, 9000))
#: how fast a drop and a flake fall [m/s], and the time a picture is open for [s]
DROP, FLAKE, OPEN = 8.0, 1.1, 1.0 / 55.0


@dataclass(frozen=True)
class Weather:
    """What there is now, each 0 (none) to 1 (rain up to 2); the ``season`` by its name."""

    rain: float = 0.0
    mist: float = 0.0
    storm: float = 0.0
    season: str = "summer"

    @property
    def snows(self) -> bool:
        return self.season == "winter"

    @property
    def sight(self) -> float | None:
        """How far one sees [m]; None: as the look has it."""
        thick = min(self.mist + 0.12 * min(self.rain, 2.0), 1.0)
        if thick <= 0:
            return None
        return float(CLEAR * (THICK / CLEAR) ** thick)


def weather(options: dict, sky: str) -> Weather:
    """The weather of a look with these options (lagoonviz.core.looks.sea_options) and sky:
    a storm brings rain and mist, an option asks for more."""
    rain, mist, storm = SKY_BRINGS.get(sky, (0.0, 0.0, 0.0))
    return Weather(
        max(rain, float(options["rain"])),
        max(mist, float(options["mist"])),
        storm,
        str(options["season"]),
    )


def fall(eye, time: float, weather: Weather) -> tuple[np.ndarray, np.ndarray]:
    """What falls round a camera at ``eye``: (n, 2, 3) both ends of the way of each drop while
    the picture is taken, and (n,) how much of it is seen (0 to 1)."""
    if weather.rain <= 0:
        return np.zeros((0, 2, 3), np.float32), np.zeros(0, np.float32)
    eye = np.asarray(eye, float)
    blows = 1.5 + 8.0 * weather.storm
    out, seen = [], []
    for k, (half, count) in enumerate(SHELLS):
        n = int(count * min(weather.rain, 2.0) * (1.0 if not weather.snows else 1.6))
        r = np.random.default_rng(700 + k)
        place = r.random((n, 3))
        speed = r.uniform(0.75, 1.15, n)
        way = np.zeros((n, 3))
        way[:, :2] = np.array(WIND) * blows * (0.35 if weather.snows else 0.8)
        way[:, 2] = -(FLAKE if weather.snows else DROP)
        way *= speed[:, None]
        at = place * 2 * half + way * float(time)
        if weather.snows:  # flakes waver
            a = r.uniform(0, 2 * np.pi, (n, 3)) + float(time) * r.uniform(0.8, 2.2, (n, 3))
            at += 0.25 * np.sin(a)
        at = eye + np.mod(at - eye, 2 * half) - half
        away = np.linalg.norm(at - eye, axis=1)
        inner = SHELLS[k - 1][0] if k else 0.6
        share = np.clip((half - away) / (0.25 * half), 0, 1) * np.clip(
            (away - 0.7 * inner) / (0.3 * inner), 0, 1
        )
        keep = share > 0
        # far off a streak stands for several: longer
        long = way[keep] * OPEN * (1.0 + 0.6 * k)
        out.append(np.stack([at[keep] - 0.5 * long, at[keep] + 0.5 * long], 1))
        seen.append(share[keep] * r.uniform(0.5, 1.0, n)[keep])
    return np.concatenate(out).astype(np.float32), np.concatenate(seen).astype(np.float32)
