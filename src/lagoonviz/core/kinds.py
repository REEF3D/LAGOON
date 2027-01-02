# SPDX-License-Identifier: GPL-3.0-or-later
"""Kinds of scene items and their editable properties.

Each kind lists its properties with defaults and limits. The properties panel in
the GUI is generated from these specs, and :func:`validate` keeps scripts and the
GUI to the same rules.

Some choices depend on the loaded data (which variables a dataset has). Such
properties name a ``provider``; the data manager lists the current choices, and
the core accepts any name so that a session can be built before its data exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MATERIALS = ("steel", "offshore structure", "concrete", "rock", "ice", "wood")
#: colour maps that were renamed or replaced; old sessions and scripts keep working
COLORMAP_ALIASES = {"cividis": "rainbow", "jet": "rainbow"}

COLORMAPS = (
    "reef3d",
    "ocean",
    "tension",
    "lagoon_blue",
    "balance",
    "viridis",
    "rainbow",
    "turbo",
    "sand",
    "seabed",
    "greys",
    "white",
)


#: maps of the "Background map" item (lagoonviz.core.data.background.SOURCE_CHOICES)
BASEMAP_SOURCES = (
    "Kartverket topo",
    "Kartverket grey",
    "Kartverket nautical chart",
    "Sentinel-2 (satellite)",
    "OpenStreetMap",
    "GeoTIFF file",
    "Tile server URL",
)
#: background maps that were renamed; old sessions, scripts and case folders keep working
BASEMAP_ALIASES = {"Sentinel-2 2017 (satellite)": "Sentinel-2 (satellite)"}
BASEMAP_PLACEMENTS = ("below the model", "at the still water level")


#: a slice that is not square to an axis (its "normal")
AT_AN_ANGLE, ALONG_A_LINE = FREE_CUTS = ("at an angle", "along a line")


@dataclass(frozen=True)
class PropertySpec:
    default: Any
    label: str
    choices: tuple[str, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None
    #: name of a data-dependent choice list (``"variables"``, ``"datasets"``, ``"cases"``)
    provider: str | None = None
    tip: str = ""
    #: also edit with a slider: "log" (for factors such as exaggeration) or "linear"
    slider: str | None = None
    #: a file name, chosen with "…" (the file dialog's filter, e.g. "Text (*.txt *.dat)")
    file: str | None = None
    #: a colour ("#rrggbb"; "" automatic), chosen from swatches
    colour: bool = False


#: whether an object casts a shadow (the bed, the water and other objects below it
#: darken in the sun's looks and in path tracing); off: it is lit, but lets the light by
_SHADOW = {
    "shadow": PropertySpec(
        True,
        "Shadow",
        tip="Casts a shadow (off: the light passes by it; the object itself is still lit)",
    )
}


def _data_source(role: str) -> dict[str, PropertySpec]:
    """Properties shared by all items that show a dataset of a case."""
    return {
        "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
        "dataset": PropertySpec(
            "", "Dataset", provider="datasets", tip=f"Output to show (empty: the {role} output)"
        ),
    }


def _white_water(where: str = "where REEF3D flags breaking") -> dict[str, PropertySpec]:
    return {
        "foam": PropertySpec(
            "medium",
            "White water",
            choices=("none", "light", "medium", "heavy"),
            tip=f"The Sea and Harbour looks (View, Viewport look): foam {where}, and where "
            "hulls and structures pass through the water (their waterline and wake), and "
            "spray where they hit hard. It needs the surface's velocity in the output. How "
            "much foam and how long it lasts: View, Sea and Harbour look",
        )
    }


def _contours(variable: str = "none") -> dict[str, PropertySpec]:
    return {
        "contour_by": PropertySpec(
            variable,
            "Contour lines of",
            provider="variables",
            tip="Draw contour lines of a variable on the surface (none: no lines)",
        ),
        "contour_levels": PropertySpec(
            10, "Contour lines", minimum=2, maximum=100, tip="About how many lines (round levels)"
        ),
        "colour_bands": PropertySpec(
            False,
            "Colour bands",
            tip="Colours in steps between round levels of the variable it is coloured by "
            "(filled contours, as a printed map), at the levels its contour lines of that "
            "variable have (about Contour lines many); the colour bar in steps too",
        ),
    }


def _vectors() -> dict[str, PropertySpec]:
    return {
        "vectors_of": PropertySpec(
            "none",
            "Vectors of",
            provider="vectors",
            tip="Draw arrows of a vector variable, e.g. the velocity, in white, black or grey "
            "(none: no arrows)",
        ),
        "vector_count": PropertySpec(
            1000, "Arrows", minimum=10, maximum=20000, tip="About how many arrows, evenly spread"
        ),
        "vector_scale": PropertySpec(
            1.0,
            "Arrow length",
            minimum=0.1,
            maximum=10.0,
            slider="log",
            tip="1: the largest arrows reach the next arrow",
        ),
    }


def _lic() -> dict[str, PropertySpec]:
    """The flow drawn as a texture of streaks (line integral convolution, core.lic)."""
    return {
        "lic_of": PropertySpec(
            "none",
            "Flow texture of",
            provider="vector_fields",
            tip="Draw the flow of a vector variable as streaks over the whole surface "
            "(line integral convolution, LIC; none: no texture). Surfaces over the bed: "
            "the horizontal flow; slices: the flow in their plane",
        ),
        "lic_strength": PropertySpec(
            0.7, "Texture strength", minimum=0.0, maximum=1.0, tip="How dark and light the streaks"
        ),
        "lic_length": PropertySpec(
            24,
            "Streak length [px]",
            minimum=4,
            maximum=64,
            tip="How far each streak reaches up and down stream, in pixels of the texture",
        ),
        "lic_size": PropertySpec(
            600,
            "Texture size [px]",
            minimum=200,
            maximum=1600,
            tip="Pixels along the longer side (finer: sharper streaks, slower: 600 takes "
            "about a second a frame, made beside the window; while the time moves 400)",
        ),
        "lic_flowing": PropertySpec(
            True,
            "Flowing streaks",
            tip="The streaks move downstream from frame to frame (films show which way the "
            "water goes); off: still",
        ),
    }


def _exaggeration(tip: str) -> dict[str, PropertySpec]:
    return {
        "exaggeration": PropertySpec(
            1.0, "Vertical scale", minimum=0.1, maximum=100.0, tip=tip, slider="log"
        )
    }


def _without_solids() -> dict[str, PropertySpec]:
    return {
        "without_solids": PropertySpec(
            False,
            "Without solids",
            tip="Cut away where it lies in the case's solids (DIVEMesh's, NHFLOW's direct "
            "forcing solids, the floating bodies): REEF3D writes its volume there too, "
            "where no water flows. Porous structures stay. CFD's free surface: also the "
            "sheets on a solid's top joined to no other water (the level set REEF3D keeps "
            "in a solid's cells)",
        )
    }


def _side_line(what: str) -> dict[str, PropertySpec]:
    """The surface drawn as a line in the 2D views from a side (its outline)."""
    return {
        "side_line": PropertySpec(
            0.0,
            "Line in side views [px]",
            minimum=0.0,
            maximum=20.0,
            tip=f"The outline of {what} drawn as a line this wide, dark blue for the water "
            "and dark brown for the bed (0: off): in the 2D views from the front, back or a "
            "side, and for a 2D case (one cell across, a thin strip) in the 3D view too; "
            "not from the top",
        ),
    }


def _grid_lines(what: str) -> dict[str, PropertySpec]:
    return {
        "grid_lines": PropertySpec(
            "off",
            "Grid lines",
            choices=("off", "dark", "white"),
            tip=f"The edges of the cells {what}: the grid the solver computed on",
        )
    }


def _colouring(variable: str, colormap: str) -> dict[str, PropertySpec]:
    return {
        "variable": PropertySpec(
            variable,
            "Colour by",
            provider="variables",
            tip="A variable to colour by with a colour map, or Solid colour: one colour, "
            "chosen below",
        ),
        "solid_color": PropertySpec(
            "",
            "Colour",
            colour=True,
            tip="The solid colour (Colour by: Solid colour); automatic: the material's or "
            "the kind's own (a bed sand, the water blue)",
        ),
        "colormap": PropertySpec(colormap, "Colour map", choices=COLORMAPS),
        "auto_range": PropertySpec(
            True,
            "Automatic range",
            tip="Fit the colour range to every frame shown (off: Range min and max hold, "
            "the same colours at every time)",
        ),
        "range_from": PropertySpec(
            "1st - 99th percentile",
            "Range from",
            choices=("1st - 99th percentile", "lowest to highest"),
            tip="The automatic range: the 1st to the 99th percentile, symmetric around zero "
            "when the values change sign (strong colours, still water white), or the "
            "lowest to the highest value, as ParaView (every extreme in range)",
        ),
        "vmin": PropertySpec(0.0, "Range min"),
        "vmax": PropertySpec(1.0, "Range max"),
        "range_percent": PropertySpec(
            100.0,
            "Range [%]",
            minimum=1.0,
            maximum=500.0,
            tip="The automatic range's min and max times this: 100 % the lowest to the "
            "highest value, 95 % 0.95 × min to 0.95 × max (values beyond take the end "
            "colours). Fit range to this frame uses it too",
        ),
        "opacity": PropertySpec(1.0, "Opacity", minimum=0.0, maximum=1.0),
        **_legend(),
    }


def _legend() -> dict[str, PropertySpec]:
    """The item's colour bar (lagoonviz.core.legend): the 3D view's, films', figures'."""
    from lagoonviz.core.legend import NUMBER_FORMATS

    return {
        "legend": PropertySpec(
            True,
            "Colour bar",
            tip="Show this item's colour bar (3D view, films, saved images, figures)",
        ),
        "legend_title": PropertySpec(
            "",
            "Bar title",
            tip=r"The colour bar's title (empty: name · variable); $\eta$ [m] for symbols",
        ),
        "legend_format": PropertySpec(
            "auto",
            "Bar numbers",
            choices=NUMBER_FORMATS,
            tip="How the colour bar's numbers are written",
        ),
        "legend_ticks": PropertySpec(
            0,
            "Bar ticks",
            minimum=0,
            maximum=11,
            tip="Numbers along the colour bar: 0 automatic (the 3D view and films: its "
            "ends; figures: round numbers), 1 the ends and the middle, 2 to 11 that "
            "many, evenly spaced from end to end",
        ),
    }


#: groups of the "Case set-up" item (lagoonviz.core.data.setup.GROUPS)
SETUP_GROUPS = {
    "domain": "Domain",
    "sides": "Sides",
    "water": "Still water",
    "zones": "Relaxation zones",
    "waves": "Waves",
    "gauges": "Gauges",
    "probes": "Probes",
    "sections": "Sections",
    "forces": "Forces",
    "bodies": "Floating bodies",
    "structures": "Structures",
    "regions": "Regions",
    "refinement": "Mesh refinement",
    "solids": "Solids",
    "bed": "Bed",
    "curvgrid": "Curvilinear grid",
    "river": "River drawn",
}
#: faces of the domain the "DIVEMesh grid" item draws its lines on
GRID_FACES = ("bottom and back", "bottom", "back", "outside")
#: groups the item starts with switched off (solids are drawn as a structure item)
_SETUP_OFF = ("solids",)
_SETUP_TIPS = {
    "domain": "The domain (B 10 of control.txt)",
    "sides": "The kinds of the domain's sides (C 11 - C 16): inflow, outflow, waves, beach",
    "water": "The still water level (F 60 of ctrl.txt)",
    "zones": "Relaxation zones of wave generation and numerical beach (B 96, B 107, B 108)",
    "waves": "Wave direction (B 105), focus point (B 81), wavemakers (X 170 - X 172)",
    "gauges": "Wave gauges and lines (P 50 - P 58, P 121 - P 147)",
    "probes": "Point, line and velocity probes (P 61 - P 67, P 88, P 144 - P 148)",
    "sections": "Discharge sections and flow files (P 167, P 168, P 230, P 240)",
    "forces": "Force boxes (P 81) and Morison cylinders (P 85)",
    "bodies": "Floating bodies, centre of gravity, moorings (X 23, X 110 - X 164, X 311 - X 322)",
    "structures": "Direct forcing (A 581 - A 589) and porous (B 210 - B 291) structures",
    "regions": "Wind areas, water level regions and others (A 276, A 372, F 72, S 74)",
    "refinement": "Mesh refinement (G 1): the boxes given (G 10, G 11; CFD: G 15, G 16) and "
    "the tiles REEF3D refines for them, each level in its colour",
    "solids": "Outlines of DIVEMesh's solids (S); the solids themselves are a structure item",
    "bed": "The bed's topo objects (T); geo.dat's points are an item of their own",
    "curvgrid": "The curvilinear grid of curvgrid.dat (G 50 2) or blocks.dat (G 50 1), on the bed",
    "river": "The river drawn on the map (river.json), before its corridor is made",
}


@dataclass(frozen=True)
class KindSpec:
    label: str
    properties: dict[str, PropertySpec]


KINDS: dict[str, KindSpec] = {
    "case": KindSpec(
        "Case",
        {
            "path": PropertySpec("", "Path", tip="REEF3D case folder, output folder or file"),
            "print_interval": PropertySpec(
                0.0,
                "Output interval [s]",
                minimum=0.0,
                tip="Time between outputs; 0 = from ctrl.txt (P 30), else frame numbers",
            ),
            "exaggeration": PropertySpec(
                1.0,
                "Vertical scale",
                minimum=0.1,
                maximum=100.0,
                slider="log",
                tip="Scales heights about the still water level, for the whole case",
            ),
            "sync_exaggeration": PropertySpec(
                True,
                "Same for all items",
                tip="Use the case's vertical scale for every item (surface, bed, bodies, "
                "slices, gauges); off: each surface and bed has its own",
            ),
            "mirror_y": PropertySpec(
                "off",
                "Mirror in y",
                choices=("off", "lower side", "upper side"),
                tip="A run of half a symmetric domain shown whole: every item of the "
                "case with its mirror image about the domain's lower or upper side in y "
                "(v and the y components of vectors turned)",
            ),
            "width_2d": PropertySpec(
                "as the 3D cases",
                "2D width",
                choices=("as the 3D cases", "own", "given"),
                tip="A 2D case (one cell across y: FNPF coupled to a 3D CFD) shown as wide "
                "as the 3D cases open beside it, its output the same at every y; own: the "
                "strip one cell wide it is; given: from 2D y from to 2D y to. Its solids, "
                "geo.dat, porous structures, rocks, boats and marina keep their own extent",
            ),
            "width_2d_gap": PropertySpec(
                True,
                "2D not under 3D",
                tip="2D width as the 3D cases: the 2D case left out over the 3D cases' x "
                "range (a coupled run's FNPF where its CFD is), so that the two do not "
                "lie on each other",
            ),
            "width_2d_from": PropertySpec(0.0, "2D y from", tip="2D width given: from y [m]"),
            "width_2d_to": PropertySpec(0.0, "2D y to", tip="2D width given: to y [m]"),
            "clock": PropertySpec(
                "automatic",
                "Clock",
                choices=("automatic", "own", "shifted"),
                tip="The case's times on the session's timeline. Automatic: a run coupled "
                "to another on that one's clock (a CFD taking its waves from FNPF, "
                "ctrl.txt B 92 61 or 62, starts its time at 0 where FNPF is at I 241: "
                "its times shifted by I 241), any other run its own; own: the run's "
                "own times; shifted: its times plus Time shift",
            ),
            "time_shift": PropertySpec(
                0.0,
                "Time shift [s]",
                tip="Clock shifted: seconds added to the case's times (outputs, time "
                "series, free surface lines), e.g. 6 for a run that starts at 6 s of "
                "another's",
            ),
            "calculated": PropertySpec(
                "",
                "Calculated fields",
                tip="New variables made of the case's, one per line or separated by ; "
                "e.g. nu_rel = eddyv / nu; speed = mag(velocity). They can be coloured "
                "by and drawn as iso-surfaces and iso-volumes like the others. Use the "
                "variables by name (a space as _), velocity.x, + - * / **, comparisons, "
                "sqrt abs exp log log10 sin cos tan arctan2 mag min max where clip, and "
                "the constants nu, rho (water), nu_air, rho_air, g, pi of ctrl.txt",
            ),
        },
    ),
    "free_surface": KindSpec(
        "Free surface",
        {
            **_data_source("free surface"),
            **_colouring("eta", "reef3d"),
            **_grid_lines("of the surface"),
            **_side_line("the free surface"),
            **_contours(),
            **_vectors(),
            **_lic(),
            **_exaggeration("Scales the surface elevation about the still water level"),
            **_white_water(),
            "hide_dry": PropertySpec(
                True,
                "Hide dry land",
                tip="Show only the wet free surface: leave it out over dry land (FNPF: no "
                "water depth; NHFLOW, SFLOW: dry cells, wetdry)",
            ),
        },
    ),
    "amr": KindSpec(
        "Free Surface AMR",
        {
            **_data_source("free surface AMR"),
            **_colouring("eta", "reef3d"),
            **_contours(),
            **_vectors(),
            **_lic(),
            **_exaggeration("Scales the surface elevation about the still water level"),
            **_white_water(),
            "patches": PropertySpec(
                True,
                "AMR patches",
                tip="Show the refined patches; off: the base grid (level 0) alone",
            ),
            "outlines": PropertySpec(
                "dark",
                "Patch outlines",
                choices=("dark", "white", "off"),
                tip="Draw the borders of the refined patches (colour by 'level' to see "
                "the refinement levels)",
            ),
            **_grid_lines("of every level"),
            "hide_dry": PropertySpec(
                True,
                "Hide dry land",
                tip="Show only the wet free surface: leave it out over dry land (FNPF: no "
                "water depth; NHFLOW, SFLOW: dry cells, wetdry)",
            ),
        },
    ),
    "bathymetry": KindSpec(
        "Bed",
        {
            **_data_source("bed"),
            **_colouring("depth", "seabed"),
            **_grid_lines("of the bed"),
            **_side_line("the bed"),
            **_contours(),
            **_vectors(),
            **_lic(),
            **_exaggeration("Scales the bed height about the still water level"),
            "hide_wet": PropertySpec(
                False,
                "Hide wet land",
                tip="Leave out the bed under still water, so only dry land shows",
            ),
        },
    ),
    "volume": KindSpec(
        "Volume",
        {
            **_data_source("volume"),
            **_colouring("velocity", "reef3d"),
            **_without_solids(),
            **_grid_lines("on the volume's outside"),
            "outline": PropertySpec(
                "off",
                "Outline",
                choices=("off", "dark", "white"),
                tip="The edges of the volume's box, as ParaView's outline; shown also with "
                "the volume switched off (then its first output's box, nothing read)",
            ),
            "surface": PropertySpec(
                True,
                "Outside",
                tip="Draw the volume's outside; off with an outline: the outline alone",
            ),
            **_contours(),
            **_vectors(),
            **_exaggeration("Scales heights about the still water level"),
        },
    ),
    "series": KindSpec(
        "Time series",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            "source": PropertySpec(
                "", "File", provider="series", tip="Gauge, 6DOF or force file of the case"
            ),
            "columns": PropertySpec(
                "", "Columns", tip="Comma-separated column names, e.g. P1, P4 or Fx, Fz"
            ),
            "gauges_3d": PropertySpec(
                True, "Gauges in 3D", tip="Show wave gauge positions in the 3D view"
            ),
            "labels": PropertySpec(
                "",
                "Line names",
                tip="Names for the legends of the plots and their figures, e.g. "
                "P1 = gauge 1; P4 = gauge 4 (empty: the column names)",
            ),
            "plot_legend": PropertySpec(
                "above the plot",
                "Legend",
                choices=("above the plot", "in the plot", "off"),
                tip="Where the Plots panel shows the lines' names (figures: inside, "
                "where they cover least; off: none)",
            ),
            "legend_values": PropertySpec(
                True, "Values at the cursor", tip="The legend gives each line's value at the time"
            ),
            "measured": PropertySpec(
                "",
                "Measured file",
                file="Measured data (*.txt *.dat *.csv *.tsv);;All files (*)",
                tip="Measurements to plot dashed with the lines (the time in the first column, "
                "one column per gauge; a header of names is allowed), and compared with them: "
                "RMSE, bias, correlation r, index of agreement d, lag",
            ),
            "measured_columns": PropertySpec(
                "",
                "Measured columns",
                tip="Which measured column goes with which line, e.g. P1 = 2; P4 = G4 (empty: "
                "the same names, else in order)",
            ),
            "measured_shift": PropertySpec(
                0.0,
                "Measured time shift [s]",
                tip="Added to the measured times (the moment the wave maker started, ...)",
            ),
        },
    ),
    "slice": KindSpec(
        "Slice",
        {
            **_data_source("volume"),
            "normal": PropertySpec(
                "y",
                "Normal",
                choices=("x", "y", "z", *FREE_CUTS),
                tip="Square to an axis; at an angle: a plane through a point, turned and "
                "leaning; along a line: upright along a line drawn from above (Draw…), like a "
                "curtain",
            ),
            "position": PropertySpec(
                0.0,
                "Position [m]",
                tip="Where the plane cuts the axis; at an angle: how far it is moved square to "
                "itself, off the point it goes through",
            ),
            "direction": PropertySpec(
                0.0,
                "Direction [°]",
                minimum=-180.0,
                maximum=180.0,
                slider="linear",
                tip="Where the cut runs, seen from above: 0 along x, 90 along y",
            ),
            "lean": PropertySpec(
                0.0,
                "Lean [°]",
                minimum=-90.0,
                maximum=90.0,
                slider="linear",
                tip="How far the cut leans from upright (90: flat)",
            ),
            "through_x": PropertySpec(0.0, "Through x [m]", tip="A point the cut goes through"),
            "through_y": PropertySpec(0.0, "Through y [m]", tip="A point the cut goes through"),
            "through_z": PropertySpec(0.0, "Through z [m]", tip="A point the cut goes through"),
            "line": PropertySpec(
                "",
                "Line",
                tip="The points of the line, seen from above: x y; x y; ... [m]",
            ),
            **_colouring("velocity", "reef3d"),
            "water_only": PropertySpec(
                False,
                "Water only",
                tip="CFD: the slice only where the level set phi >= 0 (the water), cut at "
                "its zero (the free surface)",
            ),
            "within": PropertySpec(
                "",
                "Within",
                provider="iso_volumes",
                tip="The slice only inside an iso-volume of the case, where its variable "
                "lies in its range (the water: phi from 0; a calculated field's range), "
                "following it as it changes; empty: everywhere",
            ),
            **_without_solids(),
            **_grid_lines("the slice cuts"),
            **_contours(),
            "iso_line_of": PropertySpec(
                "none",
                "Iso-line of",
                provider="variables",
                tip="The line where an iso-surface of this variable crosses the slice "
                "(e.g. phi at 0: the free surface); none: no line",
            ),
            "iso_line_value": PropertySpec(0.0, "Iso-line value", tip="Where the line lies"),
            "iso_line_colour": PropertySpec(
                "white", "Iso-line colour", choices=("white", "black", "red", "yellow")
            ),
            **_vectors(),
            **_lic(),
            **_exaggeration("Scales heights about the still water level"),
        },
    ),
    "iso_surface": KindSpec(
        "Iso-surface",
        {
            **_data_source("volume"),
            "iso_by": PropertySpec(
                "none",
                "Iso-surface of",
                provider="variables",
                tip="The variable whose surface of equal value is drawn (of a free surface "
                "or bed: its line)",
            ),
            "iso_value": PropertySpec(0.0, "Value", tip="Where the surface lies"),
            **_colouring("none", "reef3d"),
            "colours_from": PropertySpec(
                "water side",
                "Colours from",
                choices=("water side", "surface"),
                tip="CFD's free surface (phi at 0): the colours from the water just below the "
                "level set's interface band (F 45 cells of the grid it is on), alike on every "
                "AMR level; surface: at phi = 0, inside the band, where pressure and velocity "
                "depend on the cell size",
            ),
            "search": PropertySpec(
                "near the surface",
                "Searched",
                choices=("near the surface", "whole volume"),
                tip="Near the surface: a LAGOON store's volume is read only around where the "
                "surface was in the frame before (much faster for a large CFD grid); drops and "
                "bubbles away from the surface are not found. Whole volume: every level of "
                "every frame",
            ),
            **_white_water("where the water breaks (CFD's free surface, phi at 0)"),
            **_without_solids(),
            **_grid_lines("the surface crosses (with AMR: of every level)"),
            **_exaggeration("Scales heights about the still water level"),
        },
    ),
    "iso_volume": KindSpec(
        "Iso-volume",
        {
            **_data_source("volume"),
            "iso_by": PropertySpec(
                "none",
                "Iso-volume of",
                provider="variables",
                tip="The variable whose range is drawn (phi from 0 up: the water of a CFD run; "
                "of a free surface or bed: the part of it in the range)",
            ),
            "iso_min": PropertySpec(0.0, "From", tip="The part of the volume from this value"),
            "iso_max": PropertySpec(1.0, "To", tip="… up to this value"),
            **_colouring("none", "reef3d"),
            **_without_solids(),
            **_exaggeration("Scales heights about the still water level"),
        },
    ),
    "streamlines": KindSpec(
        "Streamlines",
        {
            **_data_source("volume"),
            "streamlines_of": PropertySpec(
                "velocity",
                "Streamlines of",
                provider="vector_fields",
                tip="The vector field to follow",
            ),
            "lines_in": PropertySpec(
                "volume",
                "Lines in",
                choices=("volume", "seed plane", "free surface"),
                tip="Through the volume; in the seed plane only (as on a slice); or on the "
                "free surface (its horizontal flow)",
            ),
            "seed_normal": PropertySpec(
                "y", "Seeds on plane", choices=("x", "y", "z"), tip="The plane the lines start on"
            ),
            "seed_position": PropertySpec(0.0, "Plane at [m]", tip="Where the plane cuts the axis"),
            "seeds": PropertySpec(60, "Lines", minimum=1, maximum=2000, tip="About how many lines"),
            **_colouring("velocity", "reef3d"),
            "line_width": PropertySpec(2.0, "Line width [px]", minimum=0.5, maximum=20.0),
        },
    ),
    "profile": KindSpec(
        "Free surface line",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            "source": PropertySpec(
                "",
                "Lines from",
                provider="profiles",
                tip="Free surface lines of the case (WSFLINE, WSFLINE_Y, time-averaged)",
            ),
            "shows": PropertySpec(
                "",
                "Show",
                provider="section_values",
                tip="Of a section: the surface elevation, the water and the bed under it, the "
                "depth, the velocity along or across it, ...",
            ),
            "plot": PropertySpec(
                "the line now",
                "Plot",
                choices=("the line now", "over time"),
                tip="The line at the current time, or all of the run in one picture: the place "
                "along the line against the time, coloured by the value (waves are slanted "
                "stripes: their slope is the speed)",
            ),
            "band": PropertySpec(
                False,
                "Lowest and highest",
                tip="Behind the line, between the lowest and the highest value over the run",
            ),
            "against": PropertySpec(
                "",
                "With",
                provider="other_sections",
                tip="A section of another run drawn dashed with it",
            ),
            "lines": PropertySpec("", "Lines", tip="Comma-separated line numbers (empty: all)"),
            "theory": PropertySpec(
                True, "Wave theory", tip="Also draw the wave theory (FNPF), dashed"
            ),
            "profile_3d": PropertySpec(
                True, "Lines in 3D", tip="Draw the free surface lines in the 3D view"
            ),
        },
    ),
    "vertical": KindSpec(
        "Vertical profiles",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            "source": PropertySpec(
                "",
                "Profiles from",
                provider="verticals",
                tip="Vertical profiles read from the 3D outputs of the case",
            ),
            "shows": PropertySpec(
                "",
                "Show",
                provider="vertical_values",
                tip="The velocity along the flow (the way the water goes at the place; under "
                "waves: to and fro), a part of it, the pressure, ...",
            ),
            "when": PropertySpec(
                "the time shown",
                "When",
                choices=("the time shown", "mean over time"),
                tip="The profile of the output shown, or the mean of those between From and To",
            ),
            "start": PropertySpec(0.0, "From [s]", tip="Of the mean and of lowest and highest"),
            "end": PropertySpec(0.0, "To [s]", tip="0: the end of the run"),
            "counted": PropertySpec(
                "z",
                "Heights",
                choices=("z", "above the bed", "share of the depth"),
                tip="What the heights are counted from. Share of the depth (0 the bed, 1 the "
                "surface) is best for a mean under waves, as the surface moves",
            ),
            "band": PropertySpec(
                False,
                "Lowest and highest",
                tip="Behind the profile, between the lowest and the highest value at each height",
            ),
            "log_law": PropertySpec(
                False,
                "Logarithmic law",
                tip="u = u*/κ · ln(h/z0) through the lower part of a velocity profile, with the "
                "shear velocity u* and the roughness height z0 it gives",
            ),
            "fit_to": PropertySpec(
                0.3,
                "Fitted up to",
                minimum=0.02,
                maximum=1.0,
                tip="The share of the depth above the bed the law is fitted to",
            ),
            "measured": PropertySpec(
                "",
                "Measured file",
                file="Measured data (*.txt *.dat *.csv *.tsv);;All files (*)",
                tip="Measured profiles: the height in the first column (counted as in Heights), "
                "then a column for each place",
            ),
            "against": PropertySpec(
                "",
                "With",
                provider="other_verticals",
                tip="Vertical profiles of another run drawn dashed with these",
            ),
            "together": PropertySpec(
                False, "In one plot", tip="All places in one plot instead of side by side"
            ),
            "profile_3d": PropertySpec(
                True, "Profiles in 3D", tip="Draw the profiles at their places in the 3D view"
            ),
            "size": PropertySpec(
                1.0,
                "Size in 3D",
                minimum=0.01,
                maximum=100.0,
                slider="log",
                tip="How far the profiles reach out in the 3D view",
            ),
        },
    ),
    "gauge": KindSpec(
        "Gauge",
        {
            "x": PropertySpec(0.0, "x [m]"),
            "y": PropertySpec(0.0, "y [m]"),
            "show_in_plot": PropertySpec(True, "Show in plot"),
        },
    ),
    "body": KindSpec(
        "Bodies",
        {
            **_data_source("bodies"),
            "material": PropertySpec("steel", "Material", choices=MATERIALS),
            "ship": PropertySpec(
                "as computed",
                "Drawn as",
                choices=(
                    "as computed",
                    "container ship",
                    "tanker",
                    "bulk carrier",
                    "sailing yachts",
                    "wind turbines",
                    "fish cages",
                ),
                tip="In the Harbour and Sea looks: long hulls as ships with paint, deck, deckhouse "
                "and cargo, small ones as yachts; piles and floaters with a wind turbine on them "
                "(its size follows from theirs); floating rings as fish cages. Drawn only; they "
                "move as REEF3D computed",
            ),
            **_SHADOW,
            **_colouring("none", "viridis"),
        },
    ),
    "moving": KindSpec(
        "Moving body from a file",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            "motion": PropertySpec(
                "",
                "Motion file",
                file="Tables (*.csv *.txt *.dat *.tsv);;All files (*)",
                tip="Where the body is over time: a table with the columns t, x, y, z [m], roll, "
                "pitch, yaw, named in its first line; what is missing is 0. Not part of the "
                "simulation: the water does not feel the body",
            ),
            "angles": PropertySpec(
                "as the file says",
                "Angles in",
                choices=("as the file says", "degrees", "radians"),
                tip="As the file says: by the units in its header, e.g. pitch [rad]; degrees "
                "without. A positive pitch puts the bow down",
            ),
            "shape": PropertySpec(
                "kayak", "Shape", choices=("kayak", "STL file"), tip="LAGOON's kayak, or your own"
            ),
            "shape_file": PropertySpec(
                "",
                "STL file",
                file="STL (*.stl);;All files (*)",
                tip="Its origin is the point the motion file gives, x ahead, z up",
            ),
            "scale": PropertySpec(1.0, "Size", minimum=1e-6, tip="Times the shape's own size"),
            "time_shift": PropertySpec(0.0, "Time shift [s]", tip="Added to the file's times"),
            "move_x": PropertySpec(0.0, "Moved in x [m]", tip="Added to the file's places"),
            "move_y": PropertySpec(0.0, "Moved in y [m]"),
            "move_z": PropertySpec(0.0, "Moved in z [m]"),
            "material": PropertySpec("hull", "Material", choices=MATERIALS),
            "ship": PropertySpec(
                "with its paddler",
                "Drawn as",
                choices=(
                    "as computed",
                    "with its paddler",
                    "container ship",
                    "tanker",
                    "bulk carrier",
                    "sailing yachts",
                ),
                tip="In the Harbour and Sea looks: LAGOON's kayak in its colours; long hulls of an "
                "STL file as ships, small ones as yachts",
            ),
            **_SHADOW,
            **_colouring("none", "viridis"),
        },
    ),
    "amr_blocks": KindSpec(
        "AMR blocks",
        {
            **_data_source("AMR blocks"),
            **_colouring("level", "viridis"),
            "line_width": PropertySpec(1.5, "Line width [px]", minimum=0.5, maximum=20.0),
        },
    ),
    "mooring": KindSpec(
        "Mooring lines",
        {
            **_data_source("mooring lines"),
            **_colouring("Tension", "tension"),
            "line_width": PropertySpec(3.0, "Line width [px]", minimum=0.5, maximum=20.0),
        },
    ),
    "net": KindSpec(
        "Nets",
        {
            **_data_source("nets"),
            **_colouring("Tension", "tension"),
            "line_width": PropertySpec(1.5, "Line width [px]", minimum=0.5, maximum=20.0),
        },
    ),
    "membrane": KindSpec(
        "Membranes",
        {
            **_data_source("membranes"),
            **_SHADOW,
            **_colouring("none", "reef3d"),
        },
    ),
    "structure": KindSpec(
        "Structures",
        {
            **_data_source("structures"),
            "material": PropertySpec("concrete", "Material", choices=MATERIALS),
            "ship": PropertySpec(
                "as computed",
                "Drawn as",
                choices=("as computed", "wind turbines"),
                tip="In the Harbour and Sea looks: a wind turbine on each pile that stands in the "
                "water, as large as the pile's diameter says. Drawn only",
            ),
            **_SHADOW,
            "grid_lines": PropertySpec(
                "off",
                "Outlines",
                choices=("off", "dark", "white"),
                tip="The edges of the structures; of porous structures (CFD) where one "
                "layer of stones meets the next (armour, filter, core)",
            ),
            **_colouring("none", "greys"),
        },
    ),
    "dem": KindSpec(
        "DEM elements",
        {
            **_data_source("DEM"),
            "material": PropertySpec("rock", "Material", choices=MATERIALS),
            **_SHADOW,
            **_colouring("none", "viridis"),
            "trail_outputs": PropertySpec(
                0,
                "Trail [outputs]",
                minimum=0,
                maximum=500,
                tip="Path of each element's centre (by its id) over this many outputs before",
            ),
            "displacement_from": PropertySpec(
                0.0,
                "Displacement since [s]",
                minimum=0.0,
                tip="Colour by displacement: how far each element has moved since this time "
                "(the output at or before it), e.g. once the stones have settled and before "
                "the waves arrive; 0: since the first output",
            ),
        },
    ),
    "ice": KindSpec(
        "Ice floes",
        {
            **_data_source("ice"),
            "material": PropertySpec("ice", "Material", choices=MATERIALS),
            **_SHADOW,
            **_colouring("none", "viridis"),
        },
    ),
    "rods": KindSpec(
        "Rod trees",
        {
            **_data_source("rod tree"),
            "material": PropertySpec("wood", "Material", choices=MATERIALS),
            **_SHADOW,
            **_colouring("none", "viridis"),
        },
    ),
    "setup": KindSpec(
        "Case set-up",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            **{
                f"show_{group}": PropertySpec(
                    group not in _SETUP_OFF, label, tip=_SETUP_TIPS.get(group, "")
                )
                for group, label in SETUP_GROUPS.items()
            },
            "labels": PropertySpec(
                True, "Labels", tip="Numbers of gauges and probes, kinds of sides"
            ),
        },
    ),
    "corridor": KindSpec(
        "River corridor",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            "show_points": PropertySpec(
                True, "Points", tip="The points that shape the banks (dragged in the 2D view)"
            ),
            "show_grid": PropertySpec(
                True, "Grid", tip="The curvilinear grid the corridor makes (Make grid writes it)"
            ),
        },
    ),
    "multiblock": KindSpec(
        "Multi-block grid",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            "show_points": PropertySpec(
                True,
                "Points",
                tip="The corners and the points that shape the edges (dragged in the 2D view)",
            ),
            "show_grid": PropertySpec(
                True, "Grid", tip="The cells of the blocks (Make grid writes them)"
            ),
            "show_quality": PropertySpec(
                True,
                "Quality",
                tip="Fair (orange), poor (red) and folded (dark red) cells, as dots",
            ),
            "show_issues": PropertySpec(
                True,
                "Rules",
                tip="Where a rule of DIVEMesh and REEF3D is broken (red), or warned about",
            ),
        },
    ),
    "grid": KindSpec(
        "DIVEMesh grid",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            "faces": PropertySpec(
                "bottom and back",
                "Faces",
                choices=GRID_FACES,
                tip="The faces of the domain the grid lines are drawn on",
            ),
            "every": PropertySpec(
                0,
                "Every n-th line",
                minimum=0,
                maximum=1000,
                tip="0: as many as read well (a few hundred per face); 1: every grid line",
            ),
            "partition": PropertySpec(
                True, "MPI partition", tip="The planes between the MPI ranks (M 10)"
            ),
        },
    ),
    "basemap": KindSpec(
        "Background map",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            "source": PropertySpec(
                "Kartverket topo",
                "Map",
                choices=BASEMAP_SOURCES,
                tip="Map tiles from a server (cached on disk), or a GeoTIFF of yours; the "
                "case needs a georeference (Set-up, Map)",
            ),
            "file": PropertySpec(
                "",
                "File or URL",
                tip="GeoTIFF file (an orthophoto, a chart), or a tile server URL with "
                "{z}, {x} and {y}",
            ),
            "margin": PropertySpec(
                0.5,
                "Margin",
                minimum=0.0,
                maximum=10.0,
                tip="How far the map reaches round the domain, in domain sizes",
            ),
            "placement": PropertySpec(
                "below the model",
                "Placed",
                choices=BASEMAP_PLACEMENTS,
                tip="Under the bed, or at the still water level round the domain (in 2D "
                "it lies under everything)",
            ),
            "opacity": PropertySpec(1.0, "Opacity", minimum=0.0, maximum=1.0),
            "pixels": PropertySpec(
                2048, "Resolution [px]", minimum=256, maximum=8192, tip="Along the longer side"
            ),
        },
    ),
    "geodat": KindSpec(
        "geo.dat points",
        {
            **_data_source("geo.dat"),
            **_colouring("elevation", "seabed"),
            "point_size": PropertySpec(
                5.0,
                "Point size [px]",
                minimum=1.0,
                maximum=40.0,
                tip="Size on screen: zoom in to see the spacing of the points",
            ),
        },
    ),
    "seastate": KindSpec(
        "Sea state",
        {
            **_data_source("sea state"),
            **_colouring("Hs", "rainbow"),
            **_grid_lines("of the map"),
            **_contours(),
            **_vectors(),
            "hide_dry": PropertySpec(
                True, "Hide dry land", tip="Leave out the map where SEASTATE has no water (wet)"
            ),
        },
    ),
    "statistics": KindSpec(
        "Statistics",
        {
            "case": PropertySpec("", "Case", provider="cases", tip="Case item (empty: first case)"),
            "source": PropertySpec(
                "",
                "Of",
                provider="datasets",
                tip="The surface output the statistics are of (free surface, bed; empty: the "
                "free surface)",
            ),
            "start": PropertySpec(0.0, "From [s]", minimum=0.0, tip="Start of the window"),
            "end": PropertySpec(
                0.0, "To [s]", minimum=0.0, tip="End of the window; 0: the last output"
            ),
            "of_variables": PropertySpec(
                "",
                "Variables",
                tip="The variables, separated by commas (empty: eta and velocity; a bed's "
                "elevation): their max, min, mean, time of the maximum and change",
            ),
            "wet_depth": PropertySpec(
                0.01, "Wet from [m]", minimum=0.0, tip="A water depth above this is wet"
            ),
            **_colouring("Hs", "rainbow"),
            **_contours(),
            **_vectors(),
            "hide_dry": PropertySpec(
                True, "Hide never wet", tip="Leave out where the water never came (ever_wet 0)"
            ),
        },
    ),
    "difference": KindSpec(
        "Difference",
        {
            "case": PropertySpec("", "Run", provider="cases", tip="The run (empty: first case)"),
            "source": PropertySpec(
                "",
                "Of",
                provider="difference_sources",
                tip="Its output: the free surface, the bed, ... (empty: the free surface)",
            ),
            "reference": PropertySpec(
                "",
                "Minus",
                provider="other_cases",
                tip="The reference: the run without the measure, on another grid, measured "
                "against ...; its values are taken off (empty: the other case open)",
            ),
            "reference_source": PropertySpec(
                "",
                "Its output",
                provider="reference_sources",
                tip="The reference's output (empty: the same as the run's)",
            ),
            "over": PropertySpec(
                "the time shown",
                "Over",
                choices=("the time shown", "the whole run"),
                tip="The difference at the time shown, or of the statistics of the whole run: "
                "highest depths and velocities, wave heights, arrival times (Compute)",
            ),
            "start": PropertySpec(
                0.0, "From [s]", minimum=0.0, tip="Over the whole run: start of the window"
            ),
            "end": PropertySpec(
                0.0,
                "To [s]",
                minimum=0.0,
                tip="Over the whole run: end of the window; 0: as far as both runs go",
            ),
            "reference_shift": PropertySpec(
                0.0,
                "Reference later by [s]",
                tip="Added to the reference's times, when its waves or its flood start at "
                "another time",
            ),
            "wet_depth": PropertySpec(
                0.01, "Wet from [m]", minimum=0.0, tip="A water depth above this is wet"
            ),
            **_colouring("level_diff", "reef3d"),
            **_contours(),
            **_vectors(),
        },
    ),
    "particles": KindSpec(
        "Particles",
        {
            **_data_source("particle"),
            **_colouring("velocity", "viridis"),
            "shape": PropertySpec(
                "points",
                "Draw as",
                choices=("points", "spheres"),
                tip="points: flat dots facing the view; spheres: round, lit and shaded "
                "balls in the model (Sphere radius, or with Size radius each its own)",
            ),
            "point_size": PropertySpec(
                4.0, "Point size [px]", minimum=1.0, maximum=40.0, tip="Size on screen"
            ),
            "sphere_radius": PropertySpec(
                0.005,
                "Sphere radius [m]",
                minimum=1e-5,
                maximum=100.0,
                slider="log",
                tip="With Draw as spheres: the radius of every sphere in the model "
                "(with Size radius: each particle's own radius times Radius scale instead)",
            ),
            "size_by": PropertySpec(
                "screen",
                "Size",
                choices=("screen", "radius"),
                tip="screen: every point Point size pixels (spheres: Sphere radius); "
                "radius: each particle as large as it is in the model (its radius times "
                "Radius scale; a CPM parcel that carries several, Q 78, by the cube root "
                "of its weight), smaller further away",
            ),
            "radius_scale": PropertySpec(
                1.0,
                "Radius scale",
                minimum=1e-3,
                maximum=1e6,
                tip="With Size radius: the particles drawn this many times their radius "
                "(grains of a millimetre in a flume of metres: 10 or more)",
            ),
            "trail_outputs": PropertySpec(
                0,
                "Trail [outputs]",
                minimum=0,
                maximum=500,
                tip="Path of each particle (by its id) over this many outputs before; 0: none",
            ),
        },
    ),
}


def kind_spec(kind: str) -> KindSpec:
    try:
        return KINDS[kind]
    except KeyError:
        raise ValueError(f"unknown item kind {kind!r}; known: {', '.join(KINDS)}") from None


def default_properties(kind: str) -> dict[str, Any]:
    return {key: spec.default for key, spec in kind_spec(kind).properties.items()}


def _colour(key: str, value: str) -> str:
    """A colour as "#rrggbb" (lower case; "#rgb" widened), or "" (automatic)."""
    text = value.strip().lower()
    if not text:
        return ""
    if not text.startswith("#"):
        text = "#" + text
    digits = text[1:]
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    if len(digits) != 6 or any(c not in "0123456789abcdef" for c in digits):
        raise ValueError(f"{key!r} expects a colour as #rrggbb (or empty), got {value!r}")
    return "#" + digits


def validate(kind: str, key: str, value: Any) -> Any:
    """Check and coerce one property value; raise ``ValueError`` if it is not allowed."""
    specs = kind_spec(kind).properties
    if key not in specs:
        raise ValueError(f"{kind!r} has no property {key!r}; known: {', '.join(specs)}")
    spec = specs[key]
    default = spec.default
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{key!r} expects True or False, got {value!r}")
        return value
    if isinstance(default, int | float):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{key!r} expects a number, got {value!r}")
        value = type(default)(value)
        if spec.minimum is not None and value < spec.minimum:
            raise ValueError(f"{key!r} must be >= {spec.minimum}, got {value}")
        if spec.maximum is not None and value > spec.maximum:
            raise ValueError(f"{key!r} must be <= {spec.maximum}, got {value}")
        return value
    value = str(value)
    if spec.colour:
        return _colour(key, value)
    if key == "colormap":
        value = COLORMAP_ALIASES.get(value, value)
    elif key == "source" and kind == "basemap":
        value = BASEMAP_ALIASES.get(value, value)
    if spec.choices is not None and value not in spec.choices:
        raise ValueError(f"{key!r} must be one of {', '.join(spec.choices)}, got {value!r}")
    return value
