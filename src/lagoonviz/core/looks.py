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
SKIES: tuple[str, ...] = ("clear", "fair", "cloudy", "overcast", "hazy")
DEFAULT_SKY = "fair"
#: the looks whose sky it is
SKY_LOOKS: tuple[str, ...] = ("sea",)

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
