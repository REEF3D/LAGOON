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
    "harbour": (-0.844, 0.449, 0.292),  # low (17 degrees): long shadows, warm light
    "wave_basin": (0.22, 0.74, 0.635),  # the hall's windows, high on one long side
    "wave_flume": (0.0, 0.25, 1.0),  # the ceiling lights, nearly overhead
    "underwater": (-0.2, -0.1, 1.0),  # light from above through the surface
    "diorama": (-0.5, -0.6, 1.0),  # high and to the front: soft, short shadows
    "diorama_classic": (-0.5, -0.6, 1.0),
}

#: the skies a look with a made sky can have (the Sea look), and its own. In the evening the
#: sun is just gone where it is set to be, at night the moon stands there: lamps are lit
SKIES: tuple[str, ...] = (
    "clear",
    "fair",
    "cloudy",
    "rough",
    "overcast",
    "hazy",
    "storm",
    "evening",
    "night",
)
DEFAULT_SKY = "fair"
#: the looks whose sky it is
SKY_LOOKS: tuple[str, ...] = ("sea", "harbour")
#: their own sky
OWN_SKIES: dict[str, str] = {"harbour": "hazy"}
#: the looks in a hall: no sky, sea, land or weather around them, and light of their own
INDOOR_LOOKS: tuple[str, ...] = ("wave_basin",)
#: the looks that draw natural water (:data:`SEA_OPTIONS`), and what they are called
WATER_LOOKS: dict[str, str] = {"sea": "Sea", "harbour": "Harbour", "wave_basin": "Wave basin"}

#: what the Sea look draws besides the results: (label, tip, as by default). True or False
#: is on or off, a number an amount (1: as by default, 0: none, at most as in SEA_MOST). The
#: session keeps them (Scene.sea_look); films use them too
SEA_OPTIONS: dict[str, tuple[str, str, bool | float | str]] = {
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
    "weathering": (
        "Weathered paint",
        "Plates, joints, dirt and rust on bodies painted in several colours, and glass that "
        "mirrors. Off: even colours",
        True,
    ),
    "rollers": (
        "Rollers on breaking crests",
        "White water that tumbles down the front of a wave, heaped on the surface where the "
        "results mark it as breaking. Drawn, not computed: a grid's surface is smooth there",
        True,
    ),
    "lips": (
        "Overturning crests",
        "Where a front of the results is steep and high enough as it breaks, water leaves its top, "
        "falls ahead of it, tears and lands; the front under it is hollow. The results have one "
        "height at a place: this is drawn, not computed. Not on CFD's surface, which folds over "
        "itself",
        False,
    ),
    "wet": (
        "Wet shore",
        "Sand, rock and walls are wet, dark and shining where the results had water, up to the "
        "height it reached, and dry again. How fast they dry is drawn, not computed",
        True,
    ),
    "rapids": (
        "White water in rapids",
        "Foam on standing waves and hydraulic jumps in fast, shallow flow, which the results do "
        "not mark as breaking. Estimated from the surface velocity, not computed",
        True,
    ),
    "land": (
        "Land beyond the domain",
        "Land at the domain's edge goes on beyond it, with hills, grass, trees and houses (these "
        "can be switched off below). Drawn, not surveyed",
        False,
    ),
    "grass": (
        "Grass on land",
        "Land above the beach drawn as grass, not as sand (the bed in its default colours)",
        False,
    ),
    "trees": (
        "Trees",
        "Woods, rows along the shore and single trees on the land, away from quays and "
        "structures. Drawn, not surveyed",
        False,
    ),
    "wind": (
        "Wind in the trees",
        "Trees sway and their leaves move with the run's time, in films and while it plays. "
        "A light breeze that is drawn, not the run's wind",
        True,
    ),
    "houses": (
        "Houses",
        "Villages and sheds on the land and a town behind it, away from quays and structures. "
        "Drawn, not surveyed",
        False,
    ),
    "mountains": (
        "Mountains",
        "How high the mountains behind the coast are, as along the Norwegian coast: rock, "
        "spruce up to the tree line, snow on tops over 700 m, wooden houses at the shore. "
        "0 m: a flat coast. Only where the domain's edge is land; with surroundings from maps "
        "the land has its real heights. Drawn, not surveyed",
        0.0,
    ),
    "skerries": (
        "Skerries",
        "Low rocky islands in front of the coast, as along the Norwegian one, with a lighthouse. "
        "They keep clear of the domain and of the water straight out from it. Drawn only: the "
        "waves do not know of them. With surroundings from maps there are only the real islands",
        False,
    ),
    "rubble": (
        "Loose stones on steep banks",
        "Blocks on the steep banks of rivers and shores that the grid shows as smooth slopes, as "
        "large as the bank's height says; beds with cells up to 6 m. Drawn, not surveyed: the "
        "water does not feel them",
        False,
    ),
    "real": (
        "Surroundings from maps",
        "Water, woods, roads and buildings around the domain from OpenStreetMap, the land's "
        "heights from Copernicus, for a case with a georeference. Downloaded once, then kept. "
        "Off, or where nothing is to be had: made up",
        False,
    ),
    "buildings": (
        "Buildings of the run as houses",
        "Blocks that stand up from the land, in the bed or as solids, as a town is put into a "
        "flood model, with windows, doors and roofs. As high as the run's walls; columns through "
        "the whole domain get one or two floors. What is on the walls is drawn",
        False,
    ),
    "streets": (
        "Streets between them",
        "With the buildings of the run as houses: carriageways, kerbs, paving and street lamps "
        "between them, laid half way from block to block. Drawn: the bed stays as it is",
        True,
    ),
    "mud": (
        "Muddy water",
        "How brown the water is and how little one sees through it, as in a flood; where it has "
        "been it leaves silt on the ground and a line on walls. 0 %: clear",
        0.0,
    ),
    "debris": (
        "Flotsam",
        "Planks, branches, crates and barrels that the water picks up; they drift with the "
        "velocity of the run. Drawn: they do not act on the water. Not in films that run much "
        "faster than nature, where they would only flash up. 100 %: some",
        0.0,
    ),
    "people": (
        "People",
        "People on beaches, quays and in streets, some of them walking, to show how large things "
        "are. Only where the run stays dry. 100 %: some",
        0.0,
    ),
    "cars": (
        "Parked cars",
        "Cars along the buildings of the run and by drawn houses, where the run stays dry. "
        "100 %: some",
        0.0,
    ),
    "depths": (
        "Water depth in colours up to",
        "The water in the colours of its depth, from pale at none to dark at this depth, with "
        "a colour bar, from the free surface and the bed. 0 m: off",
        0.0,
    ),
    "season": (
        "Season",
        "Autumn: birches and broadleaf trees turn yellow and red. Winter: they are bare, snow lies "
        "on spruces, land, roofs and quays above the water, and rain falls as snow",
        "summer",
    ),
    "rain": (
        "Rain",
        "Rain in the air, its rings on the water, wet ground; snow in winter. The sky Storm brings "
        "rain by itself. Drawn, not the run's weather",
        0.0,
    ),
    "mist": (
        "Mist",
        "How short one sees: 9 km at a little, 200 m at 100 %. The sky Storm brings some",
        0.0,
    ),
    "film": (
        "Film tones",
        "The picture graded like a film: softer colours, deeper shadows, darker corners. "
        "Not while something is coloured by values: its colours stay those of the colour bar",
        False,
    ),
    "lens": (
        "Film camera",
        "Stronger than the film tones: more contrast, bright light that glows, darker corners "
        "and a fine grain. It changes the colours of values too. Off: the colours as they are",
        False,
    ),
    "camera": (
        "Camera look",
        "The picture as a camera takes it: a little more contrast, crisp, bright light (the sun "
        "on the water, lamps) that glows. Not while something is coloured by values: its colours "
        "stay those of the colour bar; nor with the film camera, which has its own",
        True,
    ),
    "cloud_shadows": (
        "Cloud shadows",
        "The clouds of a fair, cloudy or hazy sky throw their shadows on land and sea, where the "
        "sky has them.",
        True,
    ),
    "clouds": (
        "Moving clouds (films)",
        "In a film the clouds go over the sky with the run's time, at 10 m/s; the picture on "
        "screen keeps them still. Takes longer to render",
        False,
    ),
    "wake": (
        "Ship waves",
        "The short waves that follow a moving ship, where the grid is too coarse to have them "
        "in the results: from linear theory for her speed and the depth. Drawn, not computed: "
        "they only tilt the light",
        False,
    ),
    "lines": (
        "Contour lines of the results",
        "Lines on the water where the free surface's variable (its elevation, by default) has "
        "round values over its colour range",
        False,
    ),
    "loads": (
        "Mooring lines coloured by tension",
        "Off: drawn as ropes in the Harbour look",
        False,
    ),
    "forces": (
        "Forces on floating bodies",
        "The water's horizontal force on each body as an arrow over it, with its size, from the "
        "run's time series. Each body has its own scale: its largest force the longest arrow",
        False,
    ),
    "results": (
        "Colours of the results",
        "The free surface's variable (its elevation, by default) as a tint on the realistic "
        "water. 0 %: the water alone; 100 %: its colours in full",
        0.0,
    ),
    "ripples": (
        "Short waves",
        "How strong the short waves are that are drawn on the water, below what the grid "
        "resolves. They only tilt the light: the surface keeps its heights. 0 %: none",
        1.0,
    ),
    "wind_waves": (
        "Wind waves",
        "The significant height of waves of the wind that are too short for the grid, drawn on "
        "the water with real heights (1 m: some 20 m long). Lower where the run's own waves are, "
        "as behind a breakwater. The run does not know of them: no loads. 0 cm: none",
        0.0,
    ),
    "foam": (
        "Foam",
        "How much of the white on the water is drawn where the results have it: at breaking "
        "crests, structures and hulls. 100 %: as by default; 0 %: none. The free surface's White "
        "water (Properties) sets it with the spray, for one item",
        1.0,
    ),
    "foam_life": (
        "Foam lasts",
        "How long foam stays on the water after a crest broke. 100 %: as estimated from the "
        "water's depth; 0 %: only where the water breaks now",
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
    "hall": (
        "Hall around the basin",
        "The basin's walls, the floor around it, the hall with its windows and lamps, as large as "
        "the domain asks for. Walls and ceiling are left out where the view is from outside. "
        "Drawn, not computed. Off: the domain alone; the water still mirrors the hall",
        False,
    ),
    "fittings": (
        "Wave maker, railing and cabinets",
        "The boards of a wave maker at the side the waves come from (x at its lowest), the railing "
        "and what stands along the hall's walls. Drawn, not computed",
        False,
    ),
    "caustics": (
        "Net of light on the floor",
        "The waves of the results gather the light under their crests and spread it under their "
        "troughs: from the curvature of the computed surface",
        False,
    ),
    "soft_light": (
        "Soft light",
        "How much the light of the hall's lamps and windows is spread, as by a cloth under them. "
        "0 %: the water mirrors each lamp and window as it is; 100 %: an even shine",
        0.0,
    ),
}
#: the same in groups, as the settings' window shows them
SEA_GROUPS: dict[str, tuple[str, ...]] = {
    "Water": (
        "ocean",
        "spray",
        "rollers",
        "lips",
        "wet",
        "rotor_wash",
        "rapids",
        "wake",
        "ripples",
        "wind_waves",
        "foam",
        "foam_life",
        "whitecaps",
        "spray_strength",
    ),
    "Results": ("results", "lines", "loads", "forces", "depths"),
    "Surroundings": (
        "land",
        "grass",
        "trees",
        "wind",
        "houses",
        "rubble",
        "skerries",
        "real",
        "mountains",
    ),
    "Flood, people and cars": ("buildings", "streets", "mud", "debris", "people", "cars"),
    "Weather and season": ("cloud_shadows", "clouds", "season", "rain", "mist"),
    "Picture": ("weathering", "camera", "film", "lens"),
    "Wave basin": ("hall", "fittings", "caustics", "soft_light"),
}
SEA_MOST: dict[str, float] = {
    "mud": 1.0,
    "debris": 3.0,
    "people": 3.0,
    "cars": 3.0,
    "depths": 50.0,
    "rain": 2.0,
    "mist": 1.0,
    "results": 1.0,
    "soft_light": 1.0,
    "ripples": 2.0,
    "wind_waves": 3.0,
    "whitecaps": 2.0,
    "foam": 2.0,
    "foam_life": 3.0,
    "spray_strength": 5.0,
    "mountains": 1500.0,
}
#: what the water is coloured by with its depth shown, and its colours
DEPTHS, DEPTHS_COLOURS = "water depth", "ocean"
#: options that are one of several
SEA_CHOICES: dict[str, tuple[str, ...]] = {"season": ("summer", "autumn", "winter")}
#: options that are not shares: their unit and the step they are set in
SEA_UNITS: dict[str, tuple[str, float]] = {
    "mountains": ("m", 50.0),
    "depths": ("m", 1.0),
    "wind_waves": ("cm", 10.0),
}
#: how many of an option's unit there are in one of its value: shares in %, metres in cm
SEA_SCALES: dict[str, int] = {"%": 100, "cm": 100, "m": 1}
#: what there is in a hall only, and of all the rest what there is in one too
HALL_OPTIONS: tuple[str, ...] = SEA_GROUPS["Wave basin"]
INDOOR_OPTIONS: tuple[str, ...] = (
    *HALL_OPTIONS,
    *SEA_GROUPS["Results"],
    *SEA_GROUPS["Picture"],
    "spray",
    "rollers",
    "lips",
    "wet",
    "rapids",
    "wake",
    "ripples",
    "foam",
    "foam_life",
    "spray_strength",
)
#: a look's own settings where they are others than the Sea look's
OWN_OPTIONS: dict[str, dict[str, bool | float]] = {
    "harbour": {
        "grass": True,
        "land": True,
        "trees": True,
        "houses": True,
        "film": True,
        "wake": True,
    },
    "wave_basin": {
        "film": True,
        "weathering": False,
        "ripples": 0.0,
        "hall": True,
        "fittings": True,
        "caustics": True,
        "soft_light": 0.0,
    },
}


#: what each look keeps for itself when it is chosen in one of them; the rest holds for all
LOOKS_OWN: tuple[str, ...] = (
    "land",
    "grass",
    "trees",
    "houses",
    "skerries",
    "film",
    "wake",
    "mountains",
    *HALL_OPTIONS,
)


def looks_own(look: str | None) -> tuple[str, ...]:
    """The options that ``look`` keeps for itself: :data:`LOOKS_OWN`; one in a hall also those
    it has differently by itself (the Sea look's short waves are not the basin's)."""
    if look not in INDOOR_LOOKS:
        return LOOKS_OWN
    return tuple(dict.fromkeys((*LOOKS_OWN, *OWN_OPTIONS[look])))


def options_of(look: str | None) -> tuple[str, ...]:
    """The :data:`SEA_OPTIONS` that mean something in ``look`` (None: the Sea look)."""
    if look in INDOOR_LOOKS:
        return INDOOR_OPTIONS
    return tuple(name for name in SEA_OPTIONS if name not in HALL_OPTIONS)


def sea_options(
    changed: dict | None = None, look: str | None = None
) -> dict[str, bool | float | str]:
    """All of :data:`SEA_OPTIONS`, with what was changed of them (for all looks, and under
    "looks" for one: ``{"ocean": False, "looks": {"sea": {"land": True}}}``); as ``look`` has
    them by itself (None: the Sea look). Land switched on brings grass, trees and houses,
    unless these were switched off. What there is not in the look (:func:`options_of`) is off."""
    options = {name: own for name, (_, _, own) in SEA_OPTIONS.items()}
    options |= OWN_OPTIONS.get(look or "", {})
    given = {k: v for k, v in (changed or {}).items() if k != "looks"}
    if look in INDOOR_LOOKS:
        given = {k: v for k, v in given.items() if k not in looks_own(look)}
    given |= (changed or {}).get("looks", {}).get(look or "sea", {})
    wanted = any(given.get(name) for name in ("real", "mountains", "skerries"))
    if wanted:  # they want to be seen
        options |= {"land": True}
    if given.get("land") or wanted:  # not a desert
        options |= {"grass": True, "trees": True, "houses": True}
    unknown = set(given) - set(options)
    if unknown:
        raise ValueError(f"unknown {', '.join(sorted(unknown))}: {', '.join(options)}")
    for name, value in given.items():
        if name in SEA_CHOICES:
            if value not in SEA_CHOICES[name]:
                raise ValueError(f"{name}: one of {', '.join(SEA_CHOICES[name])}, got {value!r}")
            options[name] = value
            continue
        amount = not isinstance(options[name], bool)
        options[name] = min(max(float(value), 0.0), SEA_MOST[name]) if amount else bool(value)
    if look is not None:
        for name in set(options) - set(options_of(look)):
            own = SEA_OPTIONS[name][2]
            options[name] = own if isinstance(own, str) else type(own)(0)
    return options


#: where the engineering looks (studio, ocean) put the sun
DEFAULT_SUN: tuple[float, float, float] = (-0.9, -0.4, 0.6)

#: looks that show things as they are in nature: item kinds that such a look draws in
#: natural colours (water, sand) while they have their default colours by a variable.
#: Any other variable, colour map or solid colour chosen is kept
NATURAL_KINDS: dict[str, tuple[str, ...]] = {
    "sea": ("free_surface", "amr", "bathymetry"),
    "harbour": ("free_surface", "amr", "bathymetry", "structure", "mooring"),
    "wave_basin": ("free_surface", "amr", "bathymetry", "structure", "mooring"),
}


def drawn_natural(
    look: str | None, kind: str, default_colours: bool, options: dict | None = None
) -> bool:
    """Whether a look draws an item in natural colours, not by its variable (so it has no
    colour bar either). ``options``: the look's (:func:`sea_options`); results shown on the
    water and tensions on the lines keep their variable."""
    if options is not None and look in WATER_LOOKS:
        if kind in ("free_surface", "amr") and options["depths"] > 0:
            return False
        if kind in ("free_surface", "amr") and (options["results"] > 0 or options["lines"]):
            return False
        if kind == "mooring" and options["loads"]:
            return False
    return default_colours and kind in NATURAL_KINDS.get(look or "", ())
