# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What a case's report shows: its figures, and its blocks (:mod:`lagoonviz.core.report`)
as HTML for the PDF. :mod:`lagoonviz.gui.report_writer` writes the file."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import numpy as np

from lagoonviz.core.data.series import PLACED, default_columns
from lagoonviz.core.report import (
    Block,
    Figure,
    Heading,
    Paragraph,
    Parts,
    Table,
    column_shares,
    png_size,
)

#: time series that come as figures, by their group, and how many of each
SERIES = {
    "wave gauges": 1, PLACED: 1, "forces": 2, "VRANS forces": 1, "run-up": 1, "6DOF": 1,
    "sediment": 1,
}  # fmt: skip
#: points of a line in a figure
POINTS = 3000


def _series_figures(folder: Path, place: Path) -> list[tuple[str, Path, str]]:
    """The main time series of a run, drawn: ("results", PNG, caption)."""
    from lagoonviz.core.campaign_results import Run, series_sources
    from lagoonviz.render.figure import FigureSpec, _context, _figure, _label, save_figure

    run = Run(folder)
    spec = FigureSpec(width_mm=160.0, dpi=220)
    out: list[tuple[str, Path, str]] = []
    left = dict(SERIES)
    for source in series_sources([run]):
        if left.get(source.group, 0) <= 0 or "theor" in source.name.lower():
            continue
        if source.group == "6DOF" and not source.name.endswith("motion"):
            continue
        if source.group == PLACED and {"Q", "net inflow"} & set(source.columns):
            continue  # (:func:`water_of`)
        table = run.series(source.name)
        lines = _lines(source, table)
        if not lines:
            continue
        left[source.group] -= 1
        with _context(spec):
            figure = _figure(spec, 24.0 * len(lines) + 14.0)
            axes = figure.subplots(len(lines), 1, sharex=True, squeeze=False)[:, 0]
            for ax, (name, unit, values) in zip(axes, lines, strict=True):
                step = max(1, len(table.time) // POINTS)
                ax.plot(table.time[::step], values[::step], color=spec.palette[0], linewidth=0.8)
                ax.set_ylabel(_label(name, unit))
                ax.margins(x=0)
            axes[-1].set_xlabel("t [s]")
        image = save_figure(figure, place / f"series{len(out) + 1}.png", spec)
        out.append(("results", image, f"{source.name}{_places(source, lines)}"))
    return out


def _lines(source, table) -> list[tuple[str, str, np.ndarray]]:
    """Up to four of a table's columns that say something: (name, unit, values)."""
    from lagoonviz.core.motion import motion_name

    out = []
    for column in default_columns(table) if source.group == PLACED else table.names:
        values = np.asarray(table.columns[column], float)
        values = np.where(np.abs(values) < 1e15, values, np.nan)
        name, unit = column, table.units.get(column, "")
        if source.group == "6DOF":
            name = motion_name(column)
            if not name:
                continue
            unit = "°" if name in ("roll", "pitch", "yaw") else "m"
        elif source.group in ("wave gauges", "run-up", "sediment"):
            unit = unit or "m"
        elif source.group in ("forces", "VRANS forces"):
            if column not in ("Fx", "Fy", "Fz"):
                continue
            unit = "N"
        if not np.isfinite(values).any() or np.nanmax(values) - np.nanmin(values) <= 0:
            continue
        out.append((name, unit, values))
    if len(out) > 4:  # over the whole row of gauges
        out = [out[round(k)] for k in np.linspace(0, len(out) - 1, 4)]
    return out


def _places(source, lines) -> str:
    said = [
        f"{name} at x {source.locations[name][0]:.4g} m"
        for name, _unit, _values in lines
        if name in source.locations
    ]
    return f": {', '.join(said)}" if said else ""


def report_figures(folder: str | Path, place: str | Path, parts: Parts | None = None):
    """The figures of a case's report as PNG files in ``place``: (section, file,
    caption). One that cannot be drawn is left out."""
    from lagoonviz.render.figure import FigureSpec, save_figure
    from lagoonviz.render.setup_sketch import setup_figure

    folder, place = Path(folder), Path(place)
    parts = parts or Parts()
    out = []
    if parts.sketch:
        spec = FigureSpec(width_mm=170.0, dpi=220)
        try:
            image = save_figure(setup_figure(folder, spec), place / "sketch.png", spec)
            out.append(("sketch", image, "The set-up: domain, zones, structures and gauges"))
        except (OSError, ValueError):
            pass
    if parts.results:
        try:
            out += _series_figures(folder, place)
        except (OSError, ValueError):
            pass
    return out


#: what the post-processing's figures show, for one that is there already
_KEPT = {
    "discharge": "Discharge",
    "balance": "Water balance",
    "flood-area": "Land under water over time",
    "flood": "Greatest depth on the land that was dry at first; grey: under water from the start",
}


def water_of(folder: str | Path, place: str | Path, parts: Parts | None = None, progress=None):
    """The discharge, water balance and flooded land of a case for its report: (what has
    ``flows`` and ``flood``, or None; figures as :func:`report_figures`). As the
    post-processing found them after the last run, else worked out now."""
    from lagoonviz.core.flood import has_flood, work_out
    from lagoonviz.core.nwt import POST_FOLDER, Recipe, is_current, read_result
    from lagoonviz.render.figure import FigureSpec
    from lagoonviz.render.flood_figures import flood_figures

    folder, parts = Path(folder), parts or Parts()
    if not (parts.results and parts.water) or not (folder / "ctrl.txt").is_file():
        return None, []
    kept = read_result(folder)
    if kept is not None and has_flood(kept) and is_current(kept):
        files = [folder / POST_FOLDER / n for n in kept.files if n.endswith(".png")]
        known = [
            (p, next((t for k, t in _KEPT.items() if p.stem.startswith(k)), "")) for p in files
        ]
        names = iter(f["name"] for f in kept.flows if f["kind"] == "balance")
        figures = []
        for path, text in known:
            if text:
                more = f": {next(names, '')}" if path.stem.startswith("balance") else ""
                figures.append(("water", path, text + more))
        if figures:
            return kept, figures
    try:
        found = work_out(folder, Recipe(), keep=False, progress=progress)
        spec = FigureSpec(width_mm=160.0, dpi=220)
        drawn = flood_figures(found, place, spec=spec)
    except (OSError, ValueError):
        return None, []
    return found, [("water", path, text) for _name, path, text in drawn]


# ======================================================================== PDF
#: sizes in px: a px is a point of the page here, whatever the screen's resolution
_CSS = """
body { font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 10px; color: #20252b; }
p.first { font-size: 15px; font-weight: bold; color: #1f3a5f; margin-top: 18px;
          margin-bottom: 5px; }
p.second { font-size: 11.5px; font-weight: bold; color: #1f3a5f; margin-top: 12px;
           margin-bottom: 4px; }
p.title { font-size: 21px; font-weight: bold; color: #1f3a5f; margin-bottom: 2px; }
p.note, p.caption { font-size: 8.5px; color: #666666; }
pre { font-family: Menlo, 'Courier New', monospace; font-size: 7px; }
td, th { font-size: 9px; text-align: left; vertical-align: top; }
th { background-color: #eef2f7; }
td.name { color: #555555; }
"""


def _html_table(table: Table) -> str:
    wide = [f"width='{100 * share:.0f}%'" for share in column_shares(table)]

    def row(cells, tag: str) -> str:
        name = " class='name'" if tag == "td" and not table.head else ""
        parts = (
            f"<{tag} {wide[k]}{name if k == 0 else ''}>{html.escape(str(cell))}</{tag}>"
            for k, cell in enumerate(cells)
        )
        return f"<tr>{''.join(parts)}</tr>"

    head = f"<thead>{row(table.head, 'th')}</thead>" if table.head else ""
    look = "border-collapse: collapse; border-color: #d5dbe3; border-style: solid;"
    rows = "".join(row(cells, "td") for cells in table.rows)
    return (
        f"<table width='100%' cellspacing='0' cellpadding='3' border='1' style='{look}'>"
        f"{head}{rows}</table>"
    )


def to_html(blocks: list[Block], width: float = 480.0) -> str:
    """The blocks as HTML for Qt's rich text, figures in it; ``width`` of a figure of
    the full width, in points."""
    out, number = [], 0
    for block in blocks:
        if isinstance(block, Heading):
            text = html.escape(block.text)
            name = ("title", "first", "second")[min(block.level, 2)]
            out.append(f"<p class='{name}'>{text}</p>")
        elif isinstance(block, Paragraph):
            text = html.escape(block.text)
            if block.style == "code":
                out.append(f"<pre>{text}</pre>")
            else:
                css = ' class="note"' if block.style == "note" else ""
                out.append(f"<p{css}>{text}</p>")
        elif isinstance(block, Table):
            if block.rows:
                out.append(_html_table(block))
        elif isinstance(block, Figure):
            number += 1
            wide, tall = png_size(block.image)
            shown = width * min(block.width_mm / 160.0, 1.0)
            shown = min(shown, 560.0 * wide / tall)
            data = base64.b64encode(block.image.read_bytes()).decode()
            out.append(
                f"<p><img src='data:image/png;base64,{data}' width='{shown:.0f}'></p>"
                f"<p class='caption'>Figure {number}: {html.escape(block.caption)}</p>"
            )
    return f"<html><head><style>{_CSS}</style></head><body>{''.join(out)}</body></html>"
