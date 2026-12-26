# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Figures of what :mod:`lagoonviz.core.flood` works out: the discharge through lines, the
water balance of an area, the land under water over time and a map of the flood, as PNG,
PDF or SVG for the post-processing and the case report."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from lagoonviz.core.flood import DOMAIN, Found
from lagoonviz.render.figure import FigureSpec, _context, colormap, save_figure
from lagoonviz.render.wave_figures import _figure

#: most lines in a figure
MOST = 7
#: the water that was there at first, the lines on the map
WATER, MARK = "#8aa0b8", "#c4302b"


def discharge_figure(curves, spec: FigureSpec | None = None):
    """The discharge through lines over time: (name, kind, table) each."""
    spec = spec or FigureSpec()
    with _context(spec):
        figure, (ax,) = _figure(spec, 60.0)
        for k, (name, _kind, flows) in enumerate(curves[:MOST]):
            ax.plot(flows.times, flows.columns["Q"], color=spec.palette[k % len(spec.palette)],
                    label=name)  # fmt: skip
        ax.axhline(0.0, color="#888888", linewidth=0.5)
        ax.margins(x=0)
        ax.set_xlabel("t [s]")
        ax.set_ylabel("Q [m³/s]")
        ax.legend(frameon=False)
        if spec.title:
            figure.suptitle(spec.title)
    return figure


def balance_figure(flows, spec: FigureSpec | None = None):
    """The balance of an area: what flows in and what is stored; what is unaccounted for."""
    spec = spec or FigureSpec()
    c, t = flows.columns, flows.times
    with _context(spec):
        figure, (top, low) = _figure(spec, 85.0, 2)
        top.plot(t, c["net inflow"], color=spec.palette[0], label="net inflow")
        top.plot(t, c["storage change"], color=spec.palette[1], linestyle="--",
                 label="change of storage")  # fmt: skip
        top.set_ylabel("Q [m³/s]")
        low.plot(t, c["inflow volume"], color=spec.palette[0], label="net inflow")
        low.plot(t, c["storage"] - c["storage"][0], color=spec.palette[1], linestyle="--",
                 label="change of storage")  # fmt: skip
        low.plot(t, c["unaccounted volume"], color=spec.palette[2], label="unaccounted")
        low.set_ylabel("V [m³]")
        low.set_xlabel("t [s]")
        for ax in (top, low):
            ax.axhline(0.0, color="#888888", linewidth=0.5)
            ax.margins(x=0)
            ax.legend(frameon=False)
        if spec.title:
            figure.suptitle(spec.title)
    return figure


def _unit(most: float) -> tuple[float, str]:
    """Square metres, or square kilometres for large areas."""
    return (1e6, "km²") if most >= 1e6 else (1.0, "m²")


def area_figure(flooded, spec: FigureSpec | None = None):
    """The land under water that was dry at first, over time."""
    spec = spec or FigureSpec()
    by, unit = _unit(float(flooded.land.max(initial=0.0)))
    with _context(spec):
        figure, (ax,) = _figure(spec, 50.0)
        ax.fill_between(flooded.times, flooded.land / by, color=spec.palette[0], alpha=0.25, lw=0)
        ax.plot(flooded.times, flooded.land / by, color=spec.palette[0])
        ax.margins(x=0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("t [s]")
        ax.set_ylabel(f"flooded land [{unit}]")
        if spec.title:
            figure.suptitle(spec.title)
    return figure


def flood_map(flooded, curves=(), spec: FigureSpec | None = None, shift=(0.0, 0.0)):
    """The greatest depth on the land that was flooded, over the shaded bed, with the water
    that was there at first and the lines and areas of ``curves``. ``shift``: of the model's
    coordinates from those of the case's files."""
    from matplotlib.colors import ListedColormap

    spec = spec or FigureSpec()
    raster, deepest = flooded.raster, flooded.deepest
    rows, columns = deepest.shape
    # (a figure needs no more pixels than it is drawn with)
    step = max(1, int(max(rows, columns) / (spec.width_mm / 25.4 * spec.dpi)))
    grid = raster.grid
    x = np.array([grid.west, grid.west + columns * grid.dx])
    y = np.array([grid.north - rows * grid.dy, grid.north])
    km = max(np.ptp(x), np.ptp(y)) >= 20_000 and not _degrees(raster)
    by = 1000.0 if km else 1.0
    extent = (*(x / by), *(y / by))
    strip = bool(max(np.ptp(x) / np.ptp(y), np.ptp(y) / np.ptp(x)) > 10)  # (a long reach: widened)
    tall = 200.0 if np.ptp(y) > np.ptp(x) else 65.0
    tall = (
        tall
        if strip
        else float(np.clip((spec.width_mm - 32.0) * np.ptp(y) / np.ptp(x) + 24.0, 50.0, 200.0))
    )
    with _context(spec):
        figure, (ax,) = _figure(spec, tall)
        how = {"extent": extent, "origin": "upper", "interpolation": "nearest"}
        if flooded.bed is not None:
            ax.imshow(_shaded(flooded.bed, raster.cell)[::step, ::step], cmap="gray", vmin=0,
                      vmax=1, **how)  # fmt: skip
        water = np.where(np.isfinite(deepest) & ~flooded.was_dry, 1.0, np.nan)
        ax.imshow(water[::step, ::step], cmap=ListedColormap([WATER]), **how)
        land = np.where(flooded.was_dry, deepest, np.nan)[::step, ::step]
        some = land[np.isfinite(land)]
        top = float(np.percentile(some, 99.5)) if len(some) else 1.0
        image = ax.imshow(land, cmap=_depths(), vmin=0, vmax=max(top, 1e-6), **how)
        if len(some):
            more = "max" if float(some.max()) > 1.001 * top else "neither"
            wide = np.ptp(x) > 1.4 * np.ptp(y)  # (a river: the bar below it)
            figure.colorbar(
                image, ax=ax, label="greatest depth on flooded land [m]", extend=more,
                location="bottom" if wide else "right", shrink=0.6 if wide else 0.8,
                aspect=30 if wide else 20,
            )  # fmt: skip
        for name, kind, flows in curves:
            if name == DOMAIN:
                continue
            corners = flows.points[:, :2] - np.asarray(shift)
            ring = np.vstack([corners, corners[:1]]) if kind == "balance" else corners
            px, py = raster.to_map(*ring.T)
            ax.plot(np.asarray(px) / by, np.asarray(py) / by, color=MARK, linewidth=1.2,
                    linestyle="--" if kind == "balance" else "-")  # fmt: skip
            ax.annotate(name, (px[0] / by, py[0] / by), color=MARK, xytext=(2, 2),
                        textcoords="offset points", fontsize=0.9 * spec.font_size)  # fmt: skip
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        unit = "°" if _degrees(raster) else "km" if km else "m"
        ax.set_aspect("auto" if strip else grid.dx / grid.dy if _degrees(raster) else 1.0)
        ax.set_xlabel(f"x [{unit}]" + ", not to scale" * strip)
        ax.set_ylabel(f"y [{unit}]")
        ax.ticklabel_format(useOffset=False, style="plain")
        if spec.title:
            ax.set_title(spec.title)
    return figure


def _depths():
    """LAGOON's blues without the palest, which are those of the land."""
    from matplotlib.colors import ListedColormap

    return ListedColormap(colormap("ocean")(np.linspace(0.18, 1.0, 256)))


def _degrees(raster) -> bool:
    from lagoonviz.core.geo.crs import is_geographic

    return bool(raster.crs) and is_geographic(raster.crs)


def _shaded(bed: np.ndarray, cell: float) -> np.ndarray:
    """The bed lit from the north-west, light grey."""
    known = np.isfinite(bed)
    z = np.where(known, bed, float(np.nanmean(bed)) if known.any() else 0.0)
    if min(z.shape) < 2:
        return np.where(known, 0.9, np.nan)
    south, east = np.gradient(z, cell)
    slope = east - south  # (down to the south-east: in the shade)
    usual = float(np.percentile(np.abs(slope[known]), 95)) if known.any() else 0.0
    light = 0.92 + 0.07 * np.clip(-slope / max(usual, 1e-9), -1, 1)
    return np.where(known, light, np.nan)


def flood_figures(
    found: Found, out: str | Path, kind: str = "png", spec: FigureSpec | None = None
) -> list[tuple[str, Path, str]]:
    """The figures of what was found, in ``out``: (what, file, caption)."""
    spec = spec or FigureSpec.from_style("REEF3D", width_mm=140.0, dpi=200)
    made: list[tuple[str, object, str]] = []
    several = [c for c in found.curves if len(c[2].times) > 1]
    lines = [c for c in several if c[1] == "discharge"]
    if lines:
        names = ", ".join(c[0] for c in lines[:MOST])
        made.append(("discharge", discharge_figure(lines, spec), f"Discharge: {names}"))
    areas = [c for c in several if c[1] == "balance"]
    for number, (name, _kind, flows) in enumerate(areas):
        stem = "balance" + (f"-{number + 1}" if number else "")
        titled = replace(spec, title=name)
        made.append((stem, balance_figure(flows, titled), f"Water balance: {name}"))
    land = found.flooded
    if land is not None and land.area > 1e-4 * float(land.water.max(initial=0.0)):
        text = "Greatest depth on the land that was dry at first; grey: under water from the start"
        made.append(("flood", flood_map(land, found.curves, spec, found.shift), text))
        if len(land.times) > 2:
            made.append(("flood-area", area_figure(land, spec), "Land under water over time"))
    out = Path(out)
    return [
        (name, save_figure(figure, out / f"{name}.{kind.lstrip('.')}", spec), text)
        for name, figure, text in made
    ]


__all__ = ["area_figure", "balance_figure", "discharge_figure", "flood_figures", "flood_map"]
