# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A campaign's numbers against its parameters as a figure (matplotlib): the plot of
the Run mode's Results, for a paper."""

from __future__ import annotations

from lagoonviz.render.figure import FigureSpec, _context, _figure, _label, place_legend

#: a marker per group beside its colour, so that a figure reads in grey too
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
#: colours told apart with colour-blind eyes too, in this order (on a light and a dark
#: ground)
COLOURS = {
    "light": ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"),
    "dark": ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"),
}


def campaign_figure(groups, x: tuple[str, str], y: tuple[str, str], spec: FigureSpec | None = None):
    """``groups``: :class:`lagoonviz.core.campaign_results.Group`; ``x``, ``y``: (name,
    unit) of the axes."""
    spec = spec or FigureSpec()
    if not groups:
        raise ValueError("no points to draw")
    if len(groups) > len(MARKERS):
        raise ValueError(f"at most {len(MARKERS)} lines in a figure")
    with _context(spec):
        figure = _figure(spec, 65.0)
        ax = figure.subplots()
        for k, group in enumerate(groups):
            fitted = group.fit is not None and group.fit.kind != "none"
            ax.plot(
                group.x,
                group.y,
                color=COLOURS["light"][k],
                marker=MARKERS[k],
                markersize=4.5,
                markeredgecolor="white",
                markeredgewidth=0.4,
                linestyle="-" if group.line and not fitted else "none",
                label=group.label,
            )
            if fitted:  # over the cell size: the fit, down to its value without grid error
                xs, ys = group.fit.curve()
                ax.plot(xs, ys, color=COLOURS["light"][k], linestyle="--", linewidth=0.8)
                ax.plot(
                    xs[:1],
                    ys[:1],
                    color=COLOURS["light"][k],
                    marker="o",
                    markersize=4.5,
                    markerfacecolor="white",
                )
        ax.set_xlabel(_label(*x))
        ax.set_ylabel(_label(*y))
        ax.margins(0.06)
        if len(groups) > 1:
            place_legend(ax, "auto")
        if spec.title:
            figure.suptitle(spec.title)
    return figure


__all__ = ["COLOURS", "MARKERS", "campaign_figure"]
