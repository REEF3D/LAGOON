# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""New cases from a scenario: waves in a flume, on a beach, a pile or a breakwater, a
channel with a pier, a weir or a groyne, a river reach, a dam break, a floating box let go
or moored in waves, the scour around a pier; or a tank of still water to build on (no Qt).

A scenario asks only what a first run needs (the water depth, the wave or the
discharge, the length, how fine), works out the rest (the wavelength, the zones,
the grid, how long to run, what to write) and writes DIVEMesh's ``control.txt``
and REEF3D's ``ctrl.txt`` with a comment on every line::

    flume = WaveFlume(solver="NHFLOW", depth=1.0, height=0.1, period=2.0)
    for name, text in flume.facts():  print(name, text)
    for level, message in flume.findings():  print(level, message)
    flume.write("~/runs/flume")       # control.txt and ctrl.txt

    channel = OpenChannel(solver="CFD", discharge=0.5, width=1.0, depth=0.5)
    weir = scenario("channel_weir", discharge=0.2, height=0.3)

:mod:`.waves`, :mod:`.flow`, :mod:`.floating` and :mod:`.blank` hold them, :mod:`.base` what
they share; :data:`SCENARIOS` lists them by name. What each asks, in words:
:mod:`lagoonviz.core.scenario_fields`.

The numbers it works out:

- waves: the wavelength from the dispersion relation, the wave theory REEF3D uses
  (linear, 2nd- or 5th-order Stokes, cnoidal: by steepness and Ursell number), the
  breaking limit (Miche), the generation zone one and the numerical beach two
  wavelengths long, gauges along the test section, the time for the waves to cross
  it (group velocity) plus ten periods;
- open channels: the mean velocity, the Froude number, the critical depth, the
  head loss along the channel (Manning-Strickler from the roughness ks), the time
  for the water to pass through three times;
- the others: what is known of their flow, named where it is shown (Synolakis' run-up of
  a solitary wave, Hunt's of breaking waves, Morison's force on a pile, the head over
  a broad-crested weir, the normal depth of a river);
- all: the cells (FNPF and NHFLOW: cells per wavelength or along x, layers in z;
  CFD: cubes, cells over the wave height or the depth), the time step, the time
  steps, the size of the output and a rough run time.

The rules of thumb (``RULES``) are LAGOON's, from REEF3D's tutorials and test
cases; :func:`lagoonviz.core.input_check.check_case` checks any case with them.
"""

from __future__ import annotations

from dataclasses import fields

from lagoonviz.core.scenarios.base import (
    COST,
    OUTPUT_BYTES,
    RECORD,
    RULES,
    SOLVER_CODES,
    SOLVER_USE,
    THEORIES,
    G,
    Grid,
    Scenario,
    breaking_height,
    group_velocity,
    wave_theory,
    wavelength,
    wavenumber,
)
from lagoonviz.core.scenarios.blank import EmptyTank
from lagoonviz.core.scenarios.floating import DecayTest, FloatingBox, PierScour
from lagoonviz.core.scenarios.flow import (
    ChannelGroyne,
    ChannelPier,
    ChannelWeir,
    DamBreak,
    OpenChannel,
    RiverReach,
)
from lagoonviz.core.scenarios.waves import (
    FNPF_SOLITARY,
    SPECTRA,
    IrregularWaves,
    SolitaryWave,
    WaveFlume,
    WavesOnBeach,
    WavesOnBreakwater,
    WavesOnPile,
)

#: the scenarios of File › New case from a scenario, by name
SCENARIOS: dict[str, type[Scenario]] = {
    kind.key: kind
    for kind in (
        EmptyTank,
        WaveFlume,
        IrregularWaves,
        SolitaryWave,
        WavesOnBeach,
        WavesOnPile,
        WavesOnBreakwater,
        OpenChannel,
        ChannelPier,
        ChannelWeir,
        ChannelGroyne,
        RiverReach,
        DamBreak,
        DecayTest,
        FloatingBox,
        PierScour,
    )
}
#: the dialog's list: a heading and the scenarios under it
GROUPS: dict[str, tuple[str, ...]] = {
    "Your own": ("empty_tank",),
    "Waves": (
        "wave_flume",
        "irregular_waves",
        "solitary_wave",
        "waves_on_beach",
        "waves_on_pile",
        "waves_on_breakwater",
    ),
    "Flow": (
        "open_channel",
        "channel_pier",
        "channel_weir",
        "channel_groyne",
        "river_reach",
        "dam_break",
    ),
    "Floating bodies and scour": ("decay_test", "floating_box", "pier_scour"),
}


def scenario(name: str, **values) -> Scenario:
    """A scenario by name (:data:`SCENARIOS`: "wave_flume", "open_channel", ...) with its
    values."""
    return SCENARIOS[name](**values)


def recorded_scenario(ctrl_text: str) -> Scenario | None:
    """The scenario a ctrl.txt was made by (its record line), None without one."""
    for line in ctrl_text.splitlines():
        if not line.startswith(RECORD):
            continue
        name, *pairs = line[len(RECORD) :].split() or [""]
        kind = SCENARIOS.get(name)
        if kind is None:
            return None
        types = {f.name: type(f.default) for f in fields(kind)}
        values = {}
        for pair in pairs:
            key, _, text = pair.partition("=")
            if key in types:
                try:
                    values[key] = text == "True" if types[key] is bool else types[key](text)
                except ValueError:
                    return None
        return kind(**values)
    return None


__all__ = [
    "FNPF_SOLITARY",
    "COST",
    "ChannelGroyne",
    "ChannelPier",
    "ChannelWeir",
    "DamBreak",
    "DecayTest",
    "FloatingBox",
    "G",
    "GROUPS",
    "Grid",
    "IrregularWaves",
    "OUTPUT_BYTES",
    "OpenChannel",
    "PierScour",
    "RECORD",
    "RULES",
    "RiverReach",
    "SCENARIOS",
    "SOLVER_CODES",
    "SOLVER_USE",
    "SPECTRA",
    "Scenario",
    "SolitaryWave",
    "THEORIES",
    "WaveFlume",
    "WavesOnBeach",
    "WavesOnBreakwater",
    "WavesOnPile",
    "breaking_height",
    "group_velocity",
    "recorded_scenario",
    "scenario",
    "wave_theory",
    "wavelength",
    "wavenumber",
]
