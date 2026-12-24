# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Where the sun reaches on the land of the Sea and Harbour looks, and how open it lies.

A mountain throws its shadow over a valley, a fjord, the houses below: kilometres that a
shadow map drawn from the sun does not reach. The land is a height over each place, so its
shadow is one too: the height over each place up to where the sun does not come
(:func:`shade`). Whatever stands there, land or a tree, is lit above it. What lies low between
slopes also sees less of the sky (:func:`openness`). NumPy and SciPy only.
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.scenery import Land

#: a sun lower than this [its height over its distance along the ground] shines as if it were
#: so high: no shadows without end
LOWEST = 0.06
#: where nothing shades: far below everything [m]
NO_SHADE = -1.0e4


def shade(land: Land, sun, around: tuple[Land, np.ndarray] | None = None) -> np.ndarray:
    """(ny, nx) heights over the water [m] up to which the land of a grid is in the shadow of
    what lies towards the ``sun`` (a vector, z up). ``around``: the land that goes on past it
    and its shade."""
    from scipy.ndimage import map_coordinates

    sun = np.asarray(sun, float)
    flat = float(np.hypot(sun[0], sun[1]))
    h = land.height.astype(np.float32)
    if flat < 1e-6:
        return np.full(h.shape, NO_SHADE, np.float32)
    fall = max(float(sun[2]) / flat, LOWEST)
    way = sun[:2] / flat
    ny, nx = h.shape
    j, i = np.mgrid[0:ny, 0:nx].astype(np.float32)

    def towards(field, steps: float):
        at = [j + way[1] * steps, i + way[0] * steps]
        return map_coordinates(field, at, order=1, mode="constant", cval=NO_SHADE)

    # what the next square towards the sun shades, then the next two, four, eight...
    step = 1.0
    made = towards(h, step) - step * land.cell * fall
    while step < max(nx, ny):
        made = np.maximum(made, towards(made, step) - step * land.cell * fall)
        step *= 2.0
    if around is not None:
        wide, theirs = around
        x, y = land.low[0] + land.cell * i, land.low[1] + land.cell * j
        at = [(y - wide.low[1]) / wide.cell, (x - wide.low[0]) / wide.cell]
        made = np.maximum(made, map_coordinates(theirs, at, order=1, mode="nearest"))
    return np.maximum(made, NO_SHADE).astype(np.float32)


def openness(land: Land) -> np.ndarray:
    """(ny, nx) how much of the sky the ground sees, 1 on the open: less in valleys and at the
    foot of slopes."""
    from scipy.ndimage import gaussian_filter

    h = np.maximum(land.height, 0.0).astype(np.float32)
    hidden = np.zeros_like(h)
    for size in (1.5, 4.0, 12.0):
        below = gaussian_filter(h, size, mode="nearest") - h
        hidden += np.clip(below / (size * land.cell), 0.0, 0.8)
    return np.clip(1.0 - 0.75 * hidden, 0.35, 1.0).astype(np.float32)


def together(land: Land, islands: Land | None) -> Land:
    """The nearer land with the islands off it on its squares."""
    from dataclasses import replace

    if islands is None:
        return land
    ny, nx = land.height.shape
    x, y = np.meshgrid(
        *(low + land.cell * np.arange(n) for low, n in zip(land.low, (nx, ny), strict=True))
    )
    theirs = islands.at(np.column_stack([x.ravel(), y.ravel()]), islands.height).reshape(ny, nx)
    return replace(land, height=np.maximum(land.height, theirs.astype(np.float32)))


def light_map(land: Land, sun, most: int = 1100):
    """[(box, map)] for the nearer land and, where there are mountains, the farther: the box
    as x, y, width and height, the map (ny, nx, 2) of :func:`shade` and :func:`openness`."""
    out, around = [], None
    for part in (land.far, land):
        if part is None:
            continue
        shades = shade(part, sun, around)
        around = around or (part, shades)
        step = int(np.ceil(max(part.height.shape) / most))
        made = np.stack([shades, openness(part)], -1)[::step, ::step]
        ny, nx = made.shape[:2]
        box = (*map(float, part.low), (nx - 1) * step * part.cell, (ny - 1) * step * part.cell)
        out.append((box, made))
    return out[::-1]
