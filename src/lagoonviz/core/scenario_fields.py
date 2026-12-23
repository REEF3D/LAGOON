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
    kind: str = "float"  # "float", "int", "bool"
    #: the letter it goes by in a run's name ("H0.1_T2")
    symbol: str = ""


FIELDS: dict[str, list[Field]] = {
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
}


__all__ = ["FIELDS", "Field"]
