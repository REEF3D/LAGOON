# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the scenarios ask, in words (no Qt): each value's label, unit, range, help and
the letter it goes by. For the dialog of File › New case from a scenario and for the
parameters of a campaign (``lagoonviz.core.campaigns``)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    """A value a scenario asks: its attribute, words, unit, range and a line of help."""

    name: str
    label: str
    unit: str = ""
    low: float = 0.0
    high: float = 1e6
    decimals: int = 3
    step: float = 0.1
    help: str = ""
    #: shown for 0 (the value LAGOON works out)
    zero: str = ""
    kind: str = "float"  # "float", "int", "bool", "choice"
    #: the letter it goes by in a run's name ("H0.1_T2")
    symbol: str = ""
    #: "choice": (value, words) of each
    options: tuple[tuple[str, str], ...] = ()


def _depth(help: str = "Still water depth in the flume") -> Field:
    return Field("depth", "Water depth", "m", 0.01, 1e4, 3, 0.1, help, symbol="d")


def _height(help: str = "From trough to crest", label: str = "Wave height") -> Field:
    return Field("height", label, "m", 0.0, 1e3, 3, 0.01, help, symbol="H")


def _period(help: str = "Regular waves", label: str = "Wave period") -> Field:
    return Field("period", label, "s", 0.1, 1e3, 3, 0.1, help, symbol="T")


def _test_section(help: str, unit: str = "wavelengths", label: str = "Test section") -> Field:
    return Field("test_section", label, unit, 0.5, 100, 1, 1.0, help, symbol="test")


def _width(help: str = "0: a 2D flume, a vertical slice along it", zero: str = "2D (a slice)"):
    return Field("width", "Width", "m", 0.0, 1e4, 3, 0.1, help, zero=zero, symbol="W")


def _resolution(help: str, label: str = "Resolution", unit: str = "cells") -> Field:
    return Field("resolution", label, unit, 0.0, 1000, 0, 5, help, zero="recommended", symbol="res")


def _slope(help: str, label: str = "Slope 1:", low: float = 0.0, zero: str = "") -> Field:
    return Field("slope", label, "", low, 1000, 1, 1.0, help, zero=zero, symbol="s")


def _duration(help: str) -> Field:
    return Field(
        "duration", "Simulated time", "s", 0.0, 1e7, 1, 1.0, help, zero="worked out", symbol="time"
    )


_LAYERS = Field(
    "layers", "Layers in z", "", 2, 200, 0, 1, "FNPF and NHFLOW", kind="int", symbol="layers"
)
_PROCESSES = Field("processes", "Processes", "", 1, 100000, 0, 1, "MPI processes", kind="int")
_CHANNEL = [
    Field(
        "discharge", "Discharge", "m³/s", 0.0, 1e6, 4, 0.1, "Through the whole width", symbol="Q"
    ),
    Field("width", "Channel width", "m", 0.01, 1e5, 3, 0.1, symbol="W"),
    Field("depth", "Water depth", "m", 0.01, 1e4, 3, 0.1, "At the outflow", symbol="d"),
    Field("length", "Channel length", "m", 0.1, 1e6, 2, 1.0, symbol="L"),
]
_ROUGHNESS = Field(
    "roughness",
    "Bed roughness ks",
    "m",
    0.0,
    10,
    4,
    0.001,
    "Equivalent sand roughness: about 2.5 grain sizes",
    symbol="ks",
)
_CHANNEL_END = [
    _ROUGHNESS,
    _resolution("CFD: cells, NHFLOW: layers", "Cells over the depth", ""),
    _duration("0: three times the time the water needs to pass through"),
    _PROCESSES,
]


_BOX = [
    Field("length", "Box length", "m", 0.01, 1e3, 3, 0.05, "Along the waves", symbol="B"),
    Field("draft", "Box draft", "m", 0.005, 1e3, 3, 0.01, "Under the still water", symbol="Dr"),
    Field("box_height", "Box height", "m", 0.01, 1e3, 3, 0.05, "Bottom to top", symbol="hb"),
]

FIELDS: dict[str, list[Field]] = {
    "empty_tank": [
        Field("length", "Length", "m", 0.01, 1e6, 3, 1.0, "Of the domain, along x", symbol="L"),
        _width("0: a 2D slice; else the domain's width along y", "2D (a slice)"),
        _depth("Still water depth, from z = 0 up"),
        Field(
            "air",
            "Air above the water",
            "m",
            0.0,
            1e4,
            3,
            0.1,
            "Room for the waves: CFD",
            zero="as the depth",
            symbol="air",
        ),
        Field(
            "cell",
            "Cell size",
            "m",
            0.0,
            1e4,
            4,
            0.01,
            "Along x and y; CFD: cubes",
            zero="recommended",
            symbol="dx",
        ),
        _LAYERS,
        _duration("0: a long wave there and back"),
        _PROCESSES,
    ],
    "wave_flume": [
        Field(
            "depth",
            "Water depth",
            "m",
            0.01,
            1e4,
            3,
            0.1,
            "Still water depth in the flume",
            symbol="d",
        ),
        Field("height", "Wave height", "m", 0.0, 1e3, 3, 0.01, "From trough to crest", symbol="H"),
        Field("period", "Wave period", "s", 0.1, 1e3, 3, 0.1, "Regular waves", symbol="T"),
        Field(
            "test_section",
            "Test section",
            "wavelengths",
            0.5,
            100,
            1,
            1.0,
            "Between the generation zone (one wavelength) and the beach (two)",
            symbol="test",
        ),
        Field(
            "width",
            "Width",
            "m",
            0.0,
            1e4,
            3,
            0.1,
            "0: a 2D flume, a vertical slice along it",
            zero="2D (a slice)",
            symbol="W",
        ),
        Field(
            "resolution",
            "Resolution",
            "cells",
            0.0,
            1000,
            0,
            5,
            "Cells per wavelength (FNPF, NHFLOW) or over the wave height (CFD)",
            zero="recommended",
            symbol="res",
        ),
        Field(
            "layers",
            "Layers in z",
            "",
            2,
            200,
            0,
            1,
            "FNPF and NHFLOW",
            kind="int",
            symbol="layers",
        ),
        Field(
            "duration",
            "Simulated time",
            "s",
            0.0,
            1e7,
            1,
            1.0,
            "0: until the waves have crossed the flume, plus ten periods",
            zero="worked out",
            symbol="time",
        ),
        Field("processes", "Processes", "", 1, 100000, 0, 1, "MPI processes", kind="int"),
    ],
    "open_channel": [
        Field(
            "discharge",
            "Discharge",
            "m³/s",
            0.0,
            1e6,
            4,
            0.1,
            "Through the whole width",
            symbol="Q",
        ),
        Field("width", "Channel width", "m", 0.01, 1e5, 3, 0.1, symbol="W"),
        Field("depth", "Water depth", "m", 0.01, 1e4, 3, 0.1, "At the outflow", symbol="d"),
        Field("length", "Channel length", "m", 0.1, 1e6, 2, 1.0, symbol="L"),
        Field(
            "roughness",
            "Bed roughness ks",
            "m",
            0.0,
            10,
            4,
            0.001,
            "Equivalent sand roughness: about 2.5 grain sizes",
            symbol="ks",
        ),
        Field(
            "two_d",
            "2D (a slice along the channel)",
            kind="bool",
            help="Off: the whole width with its side walls",
        ),
        Field(
            "resolution",
            "Cells over the depth",
            "",
            0.0,
            500,
            0,
            1,
            "CFD: cells, NHFLOW: layers",
            zero="recommended",
            symbol="res",
        ),
        Field(
            "duration",
            "Simulated time",
            "s",
            0.0,
            1e7,
            1,
            1.0,
            "0: three times the time the water needs to pass through",
            zero="worked out",
            symbol="time",
        ),
        Field("processes", "Processes", "", 1, 100000, 0, 1, "MPI processes", kind="int"),
    ],
    "irregular_waves": [
        _depth(),
        _height("The mean of the highest third of the waves", "Significant wave height Hs"),
        _period("The period of the spectrum's peak", "Peak period Tp"),
        Field(
            "spectrum",
            "Spectrum",
            help="JONSWAP: a growing wind sea; Pierson-Moskowitz: a fully developed one",
            kind="choice",
            symbol="",
            options=(("JONSWAP", "JONSWAP"), ("PM", "Pierson-Moskowitz")),
        ),
        Field(
            "gamma",
            "Peak enhancement γ",
            "",
            1.0,
            10,
            1,
            0.1,
            "How sharp JONSWAP's peak is: 3.3 on average, 1 - 7",
            symbol="g",
        ),
        Field(
            "waves",
            "Number of waves",
            "",
            1,
            1e5,
            0,
            10,
            "Peak periods simulated once the waves have crossed the flume: 100 for a first "
            "look, 1000 for the highest waves",
            symbol="N",
        ),
        Field(
            "seed",
            "Seed",
            "",
            1,
            1e6,
            0,
            1,
            "Another number gives another sea of the same spectrum",
            kind="int",
            symbol="seed",
        ),
        _test_section("Between the generation zone (one peak wavelength) and the beach (two)"),
        _width(),
        _resolution("Cells per peak wavelength (FNPF, NHFLOW) or over Hs (CFD)"),
        _LAYERS,
        _duration("0: the waves' travel plus the number of waves above"),
        _PROCESSES,
    ],
    "solitary_wave": [
        _depth(),
        _height("Above the still water"),
        _slope(
            "The slope at the flume's end; 0: a level flume with a numerical beach",
            zero="none (level)",
        ),
        _test_section(
            "Level bed before the slope, in lengths of the wave", "wave lengths", "Level bed"
        ),
        _width(),
        _resolution("Cells over the wave's length (SFLOW, FNPF, NHFLOW) or its height (CFD)"),
        _LAYERS,
        _duration("0: until the wave has run up the slope and back"),
        _PROCESSES,
    ],
    "waves_on_beach": [
        _depth("Before the slope"),
        _height(),
        _period(),
        _slope("The beach: 20 rises 1 m in 20 m", "Beach slope 1:", low=1.0),
        _test_section("Level bed between the generation zone and the slope", label="Level bed"),
        _width(),
        _resolution("Cells per wavelength (FNPF, NHFLOW) or over the wave height (CFD)"),
        _LAYERS,
        _duration("0: until the waves break steadily, plus 15 periods"),
        _PROCESSES,
    ],
    "waves_on_pile": [
        _depth(),
        _height(),
        _period(),
        Field(
            "diameter",
            "Pile diameter",
            "m",
            0.001,
            1e3,
            3,
            0.05,
            "A vertical cylinder from the bed through the surface",
            symbol="D",
        ),
        _width("0: eight diameters", "8 diameters"),
        _test_section("The pile stands in its middle"),
        _resolution("Cells per wavelength (NHFLOW) or over the wave height (CFD)"),
        _LAYERS,
        _duration("0: until the waves have crossed the flume, plus ten periods"),
        _PROCESSES,
    ],
    "waves_on_breakwater": [
        _depth(),
        _height(),
        _period(),
        Field(
            "freeboard",
            "Crest above the water",
            "m",
            -1e3,
            1e3,
            3,
            0.05,
            "Below 0: a submerged breakwater",
            symbol="Rc",
        ),
        Field("crest", "Crest width", "m", 0.01, 1e3, 3, 0.05, symbol="B"),
        _slope("Both faces: 1.5 rises 1 m in 1.5 m", "Faces 1:"),
        Field(
            "porosity",
            "Porosity",
            "",
            0.05,
            0.95,
            2,
            0.05,
            "The share of the mound that is water: 0.4 for rubble",
            symbol="n",
        ),
        Field("stone", "Stone size d50", "m", 0.0001, 10, 4, 0.01, "Mean diameter", symbol="d50"),
        _test_section("Holds the breakwater and the gauges before and behind it"),
        _width(),
        _resolution("Cells per wavelength (NHFLOW) or over the wave height (CFD)"),
        _LAYERS,
        _duration("0: until the waves have crossed the flume, plus ten periods"),
        _PROCESSES,
    ],
    "channel_pier": [
        *_CHANNEL,
        Field("diameter", "Pier diameter", "m", 0.001, 1e3, 3, 0.05, symbol="D"),
        *_CHANNEL_END,
    ],
    "channel_weir": [
        *_CHANNEL,
        Field("height", "Weir height", "m", 0.001, 1e3, 3, 0.05, "Above the bed", symbol="P"),
        Field("crest", "Crest length", "m", 0.001, 1e3, 3, 0.1, "Along the flow", symbol="B"),
        _slope("0: upright faces (CFD)", "Faces 1:", zero="upright"),
        Field(
            "two_d",
            "2D (a slice along the channel)",
            kind="bool",
            help="Off: the whole width with its side walls",
        ),
        *_CHANNEL_END[:2],
        _duration("0: one and a half times the time the water needs to pass through"),
        _PROCESSES,
    ],
    "channel_groyne": [
        *_CHANNEL,
        Field(
            "reach",
            "Groyne length",
            "m",
            0.001,
            1e4,
            3,
            0.1,
            "How far it reaches into the channel from the bank",
            symbol="G",
        ),
        Field(
            "thickness", "Groyne thickness", "m", 0.001, 1e3, 3, 0.1, "Along the flow", symbol="t"
        ),
        *_CHANNEL_END,
    ],
    "river_reach": [
        Field("discharge", "Discharge", "m³/s", 0.0, 1e6, 3, 10, symbol="Q"),
        Field("width", "Width of the bed", "m", 0.1, 1e4, 2, 1, "Between the banks", symbol="W"),
        Field("bank", "Height of the banks", "m", 0.05, 1e3, 2, 0.5, "They rise 1:2", symbol="B"),
        Field("slope", "Fall of the valley", "m/m", 1e-6, 0.1, 5, 0.0005, symbol="S"),
        _ROUGHNESS,
        Field("length", "Length of the reach", "m", 1, 1e6, 1, 100, "Along the valley", symbol="L"),
        Field(
            "bend",
            "Length of a bend",
            "m",
            0,
            1e6,
            1,
            50,
            "One full swing to both sides, along the valley",
            symbol="bend",
        ),
        Field(
            "swing",
            "Swing of the bends",
            "m",
            0,
            1e5,
            1,
            10,
            "How far they leave the valley's middle; 0: a straight river",
            zero="straight",
            symbol="swing",
        ),
        _resolution("", "Cells across the bed", ""),
        Field("layers", "Layers in z", "", 2, 200, 0, 1, "NHFLOW", kind="int", symbol="layers"),
        _duration("0: twice the time the water needs to pass through"),
        _PROCESSES,
    ],
    "dam_break": [
        Field("column", "Height of the water", "m", 0.001, 1e3, 3, 0.05, symbol="h"),
        Field("column_length", "Length of the water", "m", 0.001, 1e4, 3, 0.05, symbol="l"),
        Field("length", "Tank length", "m", 0.01, 1e4, 3, 0.1, symbol="L"),
        _width("0: a 2D tank, a vertical slice along it"),
        Field(
            "tailwater",
            "Water in the tank",
            "m",
            0.0,
            1e3,
            3,
            0.01,
            "Before the column",
            zero="none (dry)",
            symbol="tail",
        ),
        Field(
            "block",
            "Block in its way",
            "m",
            0.0,
            1e3,
            3,
            0.05,
            "The side of a square block; needs a tank width",
            zero="none",
            symbol="b",
        ),
        _resolution("", "Cells over the water", ""),
        _duration("0: until the water has gone to and fro three times"),
        _PROCESSES,
    ],
    "decay_test": [
        _depth("Still water depth"),
        *_BOX,
        Field(
            "motion",
            "It moves in",
            kind="choice",
            options=(("heave", "heave: up and down"), ("pitch", "pitch: it turns")),
            help="The one motion that is free",
        ),
        Field(
            "offset",
            "Out of place",
            "",
            -1e2,
            1e2,
            3,
            0.01,
            "Where it is let go: lifted by so many m (heave), turned by so many degrees (pitch)",
            symbol="z0",
        ),
        _resolution("", "Cells over the draft", ""),
        _LAYERS,
        _duration("0: ten natural periods"),
        _PROCESSES,
    ],
    "floating_box": [
        _depth(),
        _height(),
        _period(),
        *_BOX,
        Field(
            "surge_period",
            "Period on the mooring",
            "s",
            0.1,
            1e5,
            2,
            1.0,
            "The natural period of the surge on the springs: far above the waves'",
            symbol="Ts",
        ),
        _test_section("Holds the box and the gauges before and behind it"),
        _resolution("Cells per wavelength (FNPF, NHFLOW) or over the wave height (CFD)"),
        _LAYERS,
        _duration("0: until the waves have crossed the flume, plus ten periods"),
        _PROCESSES,
    ],
    "pier_scour": [
        *_CHANNEL,
        Field("diameter", "Pier diameter", "m", 0.001, 1e3, 3, 0.05, symbol="D"),
        Field("grain", "Sand d50", "mm", 0.05, 100, 3, 0.1, "Median grain", symbol="d50"),
        Field(
            "hours",
            "Time of the bed",
            "h",
            0.01,
            1e4,
            2,
            0.5,
            "How long the hole grows; the bed's time runs ahead of the flow's",
            symbol="h",
        ),
        *_CHANNEL_END[1:2],
        _duration("0: worked out from the time of the bed, which ends the run"),
        _PROCESSES,
    ],
}


__all__ = ["FIELDS", "Field"]
