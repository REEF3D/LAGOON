# SPDX-License-Identifier: GPL-3.0-or-later
"""LAGOON colour maps as plain NumPy lookup tables.

The interactive viewport and the figure export (matplotlib, later) use the same
tables, so a colour on screen is the colour in the paper. Each map is a list of
evenly spaced control colours, interpolated linearly in sRGB.
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.kinds import COLORMAP_ALIASES, COLORMAPS

#: line colours of time-series plots; gauges in 3D take the colour of their plot line
SERIES_PALETTES: dict[str, list[str]] = {
    "light": ["#2b4c7e", "#e07b39", "#3a9a5b", "#4f8fcf", "#c9a227", "#8e5bb0", "#6b6b6b"],
    "dark": ["#5aa2e6", "#ef8a4b", "#56b870", "#e0c04a", "#c27ad1", "#7fc4cc", "#a7b1bc"],
}

#: the water and the land halves of "seabed", deep to shallow and shore to high land
_SEABED_WATER = ["#1f3553", "#284971", "#3a6ea8", "#4f8fcf", "#8fbbe3", "#c5daee"]
_SEABED_LAND = ["#efe7d6", "#e4d9c2", "#d8c9ab", "#c8b48f"]
#: colour maps of two halves that meet at a level of the range (the still water
#: level): written "seabed@0.42" (the level at 42 % of the range, the first half
#: below it) or "seabed@0.42r" (the first half above it: a depth, positive in water)
HINGED: dict[str, tuple[list[str], list[str]]] = {"seabed": (_SEABED_WATER, _SEABED_LAND)}

_STOPS: dict[str, list[str]] = {
    # REEF3D's look: troughs in REEF3D blue, still water white, crests in warm red
    "reef3d": [
        "#2a5aa0",
        "#3f78bd",
        "#73a7dc",
        "#b8d5ef",
        "#f7f7f5",
        "#f9cdb8",
        "#f19479",
        "#de5a45",
        "#c4302b",
    ],
    # sequential for magnitudes (speed, depth): white to deep REEF3D blue
    "ocean": ["#f5f8fb", "#cfe0f1", "#8fbbe3", "#4f8fcf", "#3f78bd", "#2a5aa0"],
    # slack to taut in the REEF3D colours, without the white middle (lines on white)
    "tension": ["#2a5aa0", "#4f8fcf", "#9cc3e8", "#f19479", "#de5a45", "#c4302b"],
    # REEF3D blues: deep water to foam
    "lagoon_blue": ["#0b1d36", "#1b365d", "#2b4c7e", "#3a6ea8", "#4f8fcf", "#8fbfe6", "#d6ecfa"],
    # diverging, after cmocean "balance": troughs blue, crests red, zero light
    "balance": [
        "#181c43",
        "#1d3d8f",
        "#2a6fb8",
        "#6fa3cc",
        "#c3d7e3",
        "#f1eceb",
        "#e6bfae",
        "#d38a6c",
        "#bc4a37",
        "#8c1a26",
        "#3c0912",
    ],
    "viridis": [
        "#440154",
        "#48186a",
        "#472d7b",
        "#424086",
        "#3b528b",
        "#33638d",
        "#2c728e",
        "#26828e",
        "#21918c",
        "#1fa088",
        "#28ae80",
        "#3fbc73",
        "#5ec962",
        "#84d44b",
        "#addc30",
        "#d8e219",
        "#fde725",
    ],
    # rainbow: Google's Turbo (Mikhailov 2019, Apache-2.0; 33 stops of matplotlib's
    # table), as SEASTATE's maps, without its darkest ends (10 % cut off at each) and
    # with yellow and orange wider, green narrower: blue, cyan, green, yellow, orange
    # to red, its lightness rising and falling smoothly, without jet's bands
    # (stops at Turbo's 0.10, 0.42 at 0.38, 0.56 at 0.47, 0.80 at 0.875, 0.90)
    "rainbow": [
        "#4559cb",
        "#466be3",
        "#467df4",
        "#458cfd",
        "#3d9efe",
        "#31aff5",
        "#25c0e7",
        "#1ccdd8",
        "#18dbc5",
        "#1ce6b4",
        "#27eea4",
        "#3cf58e",
        "#55fa76",
        "#80ff53",
        "#a9fb39",
        "#c8ef34",
        "#d4e735",
        "#dfdf37",
        "#e9d539",
        "#f1cb3a",
        "#f6c33a",
        "#fbb838",
        "#fdac34",
        "#fe9e2f",
        "#fe932a",
        "#fc8423",
        "#f9751d",
        "#f46617",
        "#f05b12",
        "#e7490c",
        "#dd3d08",
        "#d02f05",
        "#c32503",
    ],
    # turbo: the same map as Google drew it, whole: from near-black blue to dark red, green
    # as wide as it is there (every fifth of matplotlib's 256 entries)
    "turbo": [
        "#30123b",
        "#36215f",
        "#3b2f80",
        "#3f3e9c",
        "#424bb5",
        "#4559cb",
        "#4666dd",
        "#4773eb",
        "#4680f6",
        "#458cfd",
        "#4099ff",
        "#38a5fb",
        "#2fb2f4",
        "#27bee9",
        "#1fc9dd",
        "#1ad4d0",
        "#18ddc2",
        "#1ae4b6",
        "#22ebaa",
        "#2ff19b",
        "#3ff68a",
        "#52fa7a",
        "#65fd69",
        "#79fe59",
        "#8bff4b",
        "#9cfe40",
        "#a9fb39",
        "#b7f735",
        "#c3f134",
        "#d0ea34",
        "#dbe236",
        "#e5d938",
        "#eecf3a",
        "#f5c53a",
        "#faba39",
        "#fdae35",
        "#fea130",
        "#fe932a",
        "#fc8423",
        "#f9751d",
        "#f46617",
        "#ef5811",
        "#e84b0c",
        "#e14109",
        "#d83706",
        "#ce2d04",
        "#c32503",
        "#b71d02",
        "#a91601",
        "#9b0f01",
        "#8b0902",
        "#7a0403",
    ],
    # sediment: deep bed dark, shallow bed light sand
    "sand": ["#2f2418", "#5a4630", "#87704f", "#b39c72", "#d9c59a", "#f3e7c9"],
    # the sea bed as a chart: blues below the still water level (deep dark), sand
    # above (the shore light, higher land darker); its two halves meet at the still
    # water level wherever that lies in the range (HINGED)
    "seabed": [*_SEABED_WATER, *_SEABED_LAND],
    # dark to mid-light grey: never paper white, so a grey bed stands out on white
    "greys": ["#1c1c1c", "#4a4a4a", "#7a7a7a", "#a6a6a6", "#c8c8c8"],
    # grey to white: low values a mid grey, high values white; plain (coloured by
    # nothing) it is pure white, shaded only by the light
    "white": ["#9ba0a6", "#d4d7db", "#ffffff"],
}

assert set(_STOPS) == set(COLORMAPS), "every colour map in kinds needs a table"


def _rgb(color: str) -> tuple[float, float, float]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def hinged(name: str, level: float, vmin: float, vmax: float, water_above=False) -> str:
    """A hinged colour map (:data:`HINGED`) with its halves meeting at ``level`` in
    the range ``vmin`` - ``vmax`` ("seabed@0.42"); other colour maps as they are.
    ``water_above``: the first half (water) above the level (a depth)."""
    base = split_hinge(name)[0]
    if base not in HINGED:
        return name
    span = vmax - vmin
    at = 0.5 if not span or not np.isfinite(span) else (level - vmin) / span
    at = min(max(float(at), 0.0), 1.0) if np.isfinite(at) else 0.5
    return f"{base}@{at:.4f}{'r' if water_above else ''}"


def split_hinge(name: str) -> tuple[str, float | None, bool]:
    """A colour map's name, where its halves meet (None: not given) and whether the
    first half lies above it ("seabed@0.42r")."""
    base, at, hinge = name.partition("@")
    if not at:
        return base, None, False
    above = hinge.endswith("r")
    try:
        return base, min(max(float(hinge.rstrip("r")), 0.0), 1.0), above
    except ValueError:
        return base, None, False


def _table(stops: list[str], t: np.ndarray) -> np.ndarray:
    rgb = np.array([_rgb(c) for c in stops], dtype=np.float64)
    x = np.linspace(0.0, 1.0, len(rgb))
    return np.stack([np.interp(t, x, rgb[:, c]) for c in range(3)], axis=1)


def lut(name: str, n: int = 256) -> np.ndarray:
    """An ``(n, 4)`` float32 RGBA table for a colour map; a hinged one
    (:func:`hinged`) with its halves meeting where its name says."""
    name, at, above = split_hinge(name)
    name = COLORMAP_ALIASES.get(name, name)
    if name not in _STOPS:
        raise ValueError(f"unknown colour map {name!r}; known: {', '.join(_STOPS)}")
    t = np.linspace(0.0, 1.0, n)
    if name in HINGED and at is not None:
        first, second = HINGED[name]
        # below the level (fraction 0 at the level, 1 at the range's low end) and above
        down = np.clip((at - t) / at, 0.0, 1.0) if at > 0 else np.zeros(n)
        up = np.clip((t - at) / (1.0 - at), 0.0, 1.0) if at < 1 else np.zeros(n)
        lower = (t < at) if 0.0 < at < 1.0 else np.full(n, at >= 1.0)
        if above:  # the first half (water) above the level: a depth
            rgb = np.where(lower[:, None], _table(second, down), _table(first, 1.0 - up))
        else:
            rgb = np.where(lower[:, None], _table(first, 1.0 - down), _table(second, up))
    else:
        rgb = _table(_STOPS[name], t)
    return np.concatenate([rgb, np.ones((n, 1))], axis=1).astype(np.float32)


def normalize(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map values to [0, 1] for a colour range (NaN stays NaN)."""
    span = vmax - vmin if vmax != vmin else 1.0
    return np.clip((values - vmin) / span, 0.0, 1.0).astype(np.float32)


def band_edges(levels, vmin: float, vmax: float) -> tuple[float, ...]:
    """The levels between colour bands inside a colour range, as fractions of it
    (strictly between 0 and 1, rising)."""
    span = vmax - vmin
    if not span or not np.isfinite(span):
        return ()
    inside = sorted({(float(v) - vmin) / span for v in levels})
    return tuple(u for u in inside if 0.0 < u < 1.0)


def banded_lut(name: str, edges, n: int = 1024) -> np.ndarray:
    """A colour map in steps (filled contours): ``(n, 4)`` RGBA, between successive
    ``edges`` (fractions of the range, :func:`band_edges`; the range's ends added)
    the colour of the step's middle. Entry i stands for the fraction i / (n - 1)."""
    e = np.concatenate([[0.0], np.asarray(sorted(edges), np.float64), [1.0]])
    u = np.arange(n) / max(n - 1, 1)
    step = np.clip(np.searchsorted(e, u, side="right") - 1, 0, len(e) - 2)
    middle = 0.5 * (e[step] + e[step + 1])
    fine = lut(name, 4096)
    return fine[np.round(middle * 4095).astype(int)]


def colors(values: np.ndarray, name: str, vmin: float, vmax: float, bands=None) -> np.ndarray:
    """RGBA colours for values (used by software paths and tests); ``bands``: the
    edges of colour bands (:func:`band_edges`), the colours in steps between them."""
    table = banded_lut(name, bands) if bands else lut(name)
    index = np.nan_to_num(normalize(values, vmin, vmax) * (len(table) - 1)).astype(int)
    return table[index]


#: colours of items shown without a variable
PLAIN_COLORS = {
    "free_surface": "#4f8fcf",
    "amr": "#4f8fcf",
    "bathymetry": "#c4ae86",  # sand
    "volume": "#9aa7b4",
    "slice": "#9aa7b4",
    "mooring": "#e0a030",
    "net": "#3f5f4a",  # dark net green
    "membrane": "#56636d",  # grey tarpaulin of a closed cage, its collar pipe
    "amr_blocks": "#ffd84a",
    "body": "#8f9aa6",
    "moving": "#c0392b",
    "structure": "#a7a39b",
    "dem": "#6f6a64",  # rock
    "ice": "#e3f1fa",
    "rods": "#9c7a4f",
    "particles": "#d0a050",  # sand grains
    "geodat": "#2b4c7e",
    "seastate": "#4f8fcf",
    "statistics": "#4f8fcf",
    "difference": "#4f8fcf",
    "iso_surface": "#8fb3d1",
    "iso_volume": "#4f8fcf",
    "streamlines": "#2b4c7e",
}
#: colours of the materials of bodies and structures
MATERIAL_COLORS = {
    "steel": "#8f9aa6",
    "offshore structure": "#f2b300",  # offshore yellow (safety yellow, as RAL 1003)
    "concrete": "#b4afa6",
    "rock": "#6f6a64",
    "ice": "#e3f1fa",
    "wood": "#9c7a4f",
}


#: the one colour of a colour map for a surface coloured by nothing
MAP_PLAIN_COLORS = {
    "sand": "#c4ae86",
    "seabed": "#d8cbb3",
    "greys": "#9a9a9a",
    "white": "#ffffff",
}


def map_plain_color(name: str) -> str:
    """One colour standing for a colour map (its middle, unless set above)."""
    name = COLORMAP_ALIASES.get(split_hinge(name)[0], split_hinge(name)[0])
    if name in MAP_PLAIN_COLORS:
        return MAP_PLAIN_COLORS[name]
    r, g, b, _ = lut(name, 3)[1]
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


#: the solid colours offered first: a set-up figure's (the Schilksee harbour), named
PAPER_PALETTE: list[tuple[str, str]] = [
    ("stone blue", "#4f8fcf"),
    ("rock grey", "#b8bdc5"),
    ("mole brown", "#6e6250"),
    ("sand", "#e7ddc7"),
    ("core", "#e9e4da"),
    ("wet sand", "#d8cbb3"),
    ("deep sea", "#284971"),
    ("light water", "#cfe0f1"),
    ("REEF3D blue", "#2a5aa0"),
    ("accent orange", "#e07b39"),
    ("crest red", "#c4302b"),
    ("kelp green", "#3a9a5b"),
    ("white", "#ffffff"),
    ("light grey", "#d4d7db"),
    ("dark grey", "#4a4a4a"),
    ("black", "#000000"),
]


def plain_color(
    kind: str,
    material: str | None = None,
    colormap: str | None = None,
    default_colormap: str | None = None,
    solid: str | None = None,
) -> str:
    """The colour of an item drawn without a variable: the solid colour chosen,
    else its material's, else the kind's own while the colour map is the kind's
    default, else the colour map's (a bed with the "white" map is white)."""
    if solid:
        return solid
    if material in MATERIAL_COLORS:
        return MATERIAL_COLORS[material]
    if colormap is not None and colormap != default_colormap:
        try:
            return map_plain_color(colormap)
        except ValueError:
            pass
    return PLAIN_COLORS.get(kind, "#cccccc")
