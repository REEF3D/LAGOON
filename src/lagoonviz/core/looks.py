# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the core knows of the looks: where each one puts its sun.

The looks themselves (colours, materials, surroundings) are the renderer's
(``lagoonviz.render.cinematic``); the sun's place is shared, so a session can
start from it and scripts know it without a renderer.
"""

#: the unit-free direction towards the sun of each cinematic look, z up
LOOK_SUNS: dict[str, tuple[float, float, float]] = {
    "open_ocean": (-0.75, -0.35, 0.56),  # low, from the side: long shadows, a glint
    "sea": (-0.88, 0.24, 0.41),  # low (24 degrees), ahead and to the side: glitter
    "wave_flume": (0.0, 0.25, 1.0),  # the ceiling lights, nearly overhead
    "underwater": (-0.2, -0.1, 1.0),  # light from above through the surface
    "diorama": (-0.5, -0.6, 1.0),  # high and to the front: soft, short shadows
    "diorama_classic": (-0.5, -0.6, 1.0),
}

#: the skies a look with a made sky can have (the Sea look), and its own
SKIES: tuple[str, ...] = ("clear", "fair", "cloudy", "rough", "overcast", "hazy")
DEFAULT_SKY = "fair"
#: the looks whose sky it is
SKY_LOOKS: tuple[str, ...] = ("sea",)

#: what the Sea look draws besides the results: (label, tip, as by default). True or False
#: is on or off, a number an amount (1: as by default, 0: none, at most as in SEA_MOST). The
#: session keeps them (Scene.sea_look); films use them too
SEA_OPTIONS: dict[str, tuple[str, str, bool | float]] = {
    "ocean": (
        "Background ocean",
        "The sea drawn on beyond the domain, out to the horizon; the waves at the domain's "
        "edge die out in it. Off: the domain alone",
        True,
    ),
    "spray": (
        "Spray",
        "Water thrown up where crests break and waves hit walls, piles, stones and hulls. "
        "Off: the foam on the water stays",
        True,
    ),
    "rotor_wash": (
        "Rotor wash",
        "The jet of a CORAL helicopter's rotor made visible: spray blown off a wet deck and "
        "up from the sea, by the velocities CORAL computed. Off: the turning rotor alone",
        True,
    ),
    "grass": (
        "Grass on land",
        "Land above the beach drawn as grass, not as sand (the bed in its default colours)",
        False,
    ),
    "weathering": (
        "Weathered paint",
        "Plates, joints, dirt and rust on bodies painted in several colours, and glass that "
        "mirrors. Off: even colours",
        True,
    ),
    "lens": (
        "Film camera",
        "The picture as a film camera takes it: more contrast, bright light that glows, "
        "darker corners and a fine grain. Off: the colours as they are",
        False,
    ),
    "ripples": (
        "Short waves",
        "How strong the short waves are that are drawn on the water, below what the grid "
        "resolves. They only tilt the light: the surface keeps its heights. 0 %: none",
        1.0,
    ),
    "whitecaps": (
        "Whitecaps",
        "Short waves that break in the wind, drawn on the water, as the short waves are: the "
        "grid does not carry them. 100 %: as in a wind of 16 m/s; 0 %: none",
        0.0,
    ),
    "spray_strength": (
        "Spray strength",
        "How high the spray is thrown. 100 %: as follows from the crest's height and the "
        "water's speed in the results; 200 %: twice as high; 0 %: none",
        1.0,
    ),
}
SEA_MOST: dict[str, float] = {"ripples": 2.0, "whitecaps": 2.0, "spray_strength": 5.0}


def sea_options(changed: dict[str, bool | float] | None = None) -> dict[str, bool | float]:
    """All of :data:`SEA_OPTIONS`, with what was changed of them."""
    options = {name: own for name, (_, _, own) in SEA_OPTIONS.items()}
    unknown = set(changed or {}) - set(options)
    if unknown:
        raise ValueError(f"unknown {', '.join(sorted(unknown))}: {', '.join(options)}")
    for name, value in (changed or {}).items():
        amount = not isinstance(options[name], bool)
        options[name] = min(max(float(value), 0.0), SEA_MOST[name]) if amount else bool(value)
    return options


#: where the engineering looks (studio, ocean) put the sun
DEFAULT_SUN: tuple[float, float, float] = (-0.9, -0.4, 0.6)

#: looks that show things as they are in nature: item kinds that such a look draws in
#: natural colours (water, sand) while they have their default colours by a variable.
#: Any other variable, colour map or solid colour chosen is kept
NATURAL_KINDS: dict[str, tuple[str, ...]] = {"sea": ("free_surface", "amr", "bathymetry")}


def drawn_natural(look: str | None, kind: str, default_colours: bool) -> bool:
    """Whether a look draws an item in natural colours, not by its variable (so it has no
    colour bar either)."""
    return default_colours and kind in NATURAL_KINDS.get(look or "", ())
