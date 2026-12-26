# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The forms of the builder's kinds, as data (no Qt): which values a kind shows,
grouped, with their labels, units and tips. The set-up's CORAL tool draws them
(``gui/panels/coral_forms.py``); a path names a value of the model ("hull.mass",
"hull.drag.3", "rotor.wind")::

    for group in FORMS["floating"]:
        group.title, [item.label for item in group.items]

The monopile turbine has a form of its own (with its estimate).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from lagoonviz.core.coral import boats as bt
from lagoonviz.core.coral import fatigue as ft
from lagoonviz.core.coral import floating as fl
from lagoonviz.core.coral import wec as wc
from lagoonviz.core.coral.monopile import FOUNDATIONS, ROTOR_MODES, WAVES, Station  # noqa: F401


@dataclass
class Field:
    label: str
    path: str
    factor: float = 1.0
    tip: str = ""
    #: when it can be changed (default: always)
    when: Callable | None = None


@dataclass
class Choice:
    label: str
    path: str
    options: dict
    tip: str = ""


@dataclass
class Check:
    label: str
    path: str
    tip: str = ""


@dataclass
class Column:
    header: str
    attr: str
    factor: float = 1.0
    #: a text column (names), else a number
    text: bool = False
    #: a yes/no column
    flag: bool = False


@dataclass
class Table:
    path: str
    #: the columns, or a function of the model that gives them
    columns: list[Column] | Callable
    row: type
    tip: str = ""
    #: rows kept at least
    least: int = 0


@dataclass
class Note:
    """A line of text from the model."""

    text: Callable


@dataclass
class Group:
    title: str
    items: list = field(default_factory=list)
    #: shown when (default: always)
    visible: Callable | None = None


def get(model, path: str):
    target = model
    for part in path.split("."):
        target = target[int(part)] if part.isdigit() else getattr(target, part)
    return target


def put(model, path: str, value) -> None:
    *parents, last = path.split(".")
    target = model
    for part in parents:
        target = target[int(part)] if part.isdigit() else getattr(target, part)
    current = target[int(last)] if last.isdigit() else getattr(target, last)
    if isinstance(current, bool):
        value = bool(value)
    elif isinstance(current, int) and not isinstance(value, str):
        value = int(round(value))
    if last.isdigit():
        target[int(last)] = value
    else:
        setattr(target, last, value)


# ------------------------------------------------------------- shared parts
def _place(depth_tip="From the still water down to the seabed") -> Group:
    return Group(
        "Position and water",
        [
            Field("x (m)", "x", tip="Where it stands in the REEF3D case"),
            Field("y (m)", "y", tip="Where it stands in the REEF3D case"),
            Field("Water depth (m)", "water_depth", tip=depth_tip),
        ],
    )


def _tower_columns(model) -> list[Column]:
    if any(s.tabled for s in model.tower):
        return [Column("z (m)", "z"), Column("m (kg/m)", "m"), Column("EI (N m²)", "EI")]
    return [Column("z (m)", "z"), Column("D (m)", "D"), Column("t (mm)", "t", 1e-3)]


def _tower() -> Group:
    return Group(
        "Tower",
        [
            Table("tower", _tower_columns, Station, "Stations from the base up", least=2),
            Field("E (GPa)", "steel.E", 1e9, "Young's modulus"),
            Field("G (GPa)", "steel.G", 1e9, "Shear modulus"),
            Field("Density (kg/m³)", "steel.rho", tip="Of the steel"),
            Field("Outfitting factor", "outfitting", tip="Multiplies the tower's steel density"),
        ],
    )


def _parts(model) -> bool:
    return model.rotor.nacelle_mass > 0


def _rna_note(model) -> str:
    r = model.rna_lumped()
    text = (
        f"{r.mass / 1000:,.1f} t, centre {r.dx:.2f} m downwind, {r.dz:.2f} m above the tower's top"
    )
    return ("Nacelle, hub and blades: " if _parts(model) else "One rigid body: ") + text


def _rna() -> list[Group]:
    return [
        Group(
            "Rotor-nacelle assembly",
            [
                Note(_rna_note),
                Field("Mass (t)", "rna.mass", 1000.0, "Rotor, hub and nacelle together"),
                Field("Centre downwind (m)", "rna.dx"),
                Field("Centre above top (m)", "rna.dz"),
                Field("Ixx (kg m²)", "rna.Ixx"),
                Field("Iyy (kg m²)", "rna.Iyy"),
                Field("Izz (kg m²)", "rna.Izz"),
            ],
            visible=lambda m: not _parts(m),
        ),
        Group(
            "Rotor-nacelle assembly",
            [
                Note(_rna_note),
                Field("Nacelle (t)", "rotor.nacelle_mass", 1000.0, "With the yaw bearing"),
                Field("Nacelle downwind (m)", "rotor.nacelle_dx"),
                Field("Nacelle above top (m)", "rotor.nacelle_dz"),
                Field("Nacelle inertia (kg m²)", "rotor.nacelle_I"),
                Field("Hub (t)", "rotor.hub_mass", 1000.0),
                Field("Hub inertia (kg m²)", "rotor.hub_inertia"),
            ],
            visible=_parts,
        ),
        Group(
            "Rotor, controller and wind",
            [
                Choice("Rotor", "rotor.mode", ROTOR_MODES),
                Field("Wind at the hub (m/s)", "rotor.wind"),
                Field("Shear exponent", "rotor.shear"),
                Field(
                    "Tower drag Cd",
                    "rotor.tower_cd",
                    tip="The wind's drag on the tower (AeroDyn's TwrCd; 0: none)",
                ),
                Field("Rated power (MW)", "rotor.P_rated", 1e6, "Electrical"),
                Field("Rated speed (rpm)", "rotor.rpm_rated"),
                Field("K (N m s²)", "rotor.K", tip="Torque law (0: from CORAL's BEM)"),
                Field("KP (s)", "rotor.KP", tip="Pitch loop (0: tuned by CORAL)"),
                Field("KI", "rotor.KI", tip="Pitch loop (0: tuned by CORAL)"),
                Field("θK (rad)", "rotor.theta_K", tip="Gain schedule (1000: none)"),
                Check("Floating compensation", "rotor.floating"),
                Check("Skewed wake", "rotor.skew"),
                Check(
                    "Skew correction × tip loss",
                    "rotor.skew_loss",
                    tip="As AeroDyn's BEM_Mod 2 (off: BEM_Mod 1)",
                ),
                Check(
                    "Drag in the induction", "rotor.drag_induction", tip="AeroDyn's AIDrag, TIDrag"
                ),
                Field("Blade elements", "rotor.blade_elements", tip="Flexible blades (0: rigid)"),
            ],
            visible=lambda m: m.rotor.modelled,
        ),
    ]


def _run(own_waves=True, damping: list | None = None) -> Group:
    items = [Choice("Waves", "waves.kind", WAVES)]
    if own_waves:
        own = lambda m: m.waves.kind in ("regular", "jonswap")  # noqa: E731
        items += [
            Field("Wave height H / Hs (m)", "waves.H", when=own),
            Field("Period T / Tp (s)", "waves.T", when=own),
            Field("Direction (°)", "waves.direction", when=own),
        ]
    items += damping or []
    items += [
        Field("Time step (s)", "dt"),
        Field("End (s)", "end"),
        Field("Output every (s)", "output_dt"),
    ]
    return Group("Waves and time", items)


def _six(label: str, path: str) -> list[Field]:
    modes = ("surge", "sway", "heave", "roll", "pitch", "yaw")
    return [Field(f"{label} {m}", f"{path}.{i}") for i, m in enumerate(modes)]


# ------------------------------------------------------------------ kinds
FLOATING = [
    _place(),
    Group(
        "Platform",
        [
            Field("Mass (t)", "hull.mass", 1000.0),
            Field("Centre of mass z (m)", "hull.cog_z", tip="Below the still water: negative"),
            Field("Ixx (kg m²)", "hull.Ixx"),
            Field("Iyy (kg m²)", "hull.Iyy"),
            Field("Izz (kg m²)", "hull.Izz"),
            Choice("Hydrodynamics", "hull.database", fl.HYDRO_KINDS),
            Field("Displaced volume (m³)", "hull.volume"),
            Field(
                "Panel solver: radius (m)",
                "hull.panel_R",
                when=lambda m: m.hull.database == "panel",
            ),
            Field(
                "Panel solver: draft (m)",
                "hull.panel_draft",
                when=lambda m: m.hull.database == "panel",
            ),
            Field("Radiation memory (s)", "hull.memory"),
            *_six("Quadratic drag", "hull.drag"),
            *_six("Linear damping", "hull.damping"),
        ],
    ),
    Group(
        "Mooring lines",
        [
            Choice("Lines", "moorings.kind", fl.LINE_KINDS),
            Field(
                "Segments (dynamic)", "moorings.nseg", when=lambda m: m.moorings.kind == "dynamic"
            ),
            Field("Diameter (m)", "moorings.type.d"),
            Field("Mass (kg/m)", "moorings.type.mass"),
            Field("EA (MN)", "moorings.type.EA", 1e6),
            Field("Cd normal", "moorings.type.Cdn"),
            Field("Ca normal", "moorings.type.Can"),
            Table(
                "moorings.lines",
                [
                    Column("anchor x", "ax"),
                    Column("y", "ay"),
                    Column("z", "az"),
                    Column("fairlead x", "fx"),
                    Column("y", "fy"),
                    Column("z", "fz"),
                    Column("L (m)", "L"),
                ],
                fl.Line,
                "Each line from its anchor on the seabed to its fairlead on the platform",
            ),
        ],
    ),
    _tower(),
    *_rna(),
    _run(damping=[Field("Tower damping (%)", "damping"), Field("at (Hz)", "f_tower")]),
]


def _efthymiou(m) -> bool:
    return m.fatigue.scf == "efthymiou"


def _frame_note(m) -> str:
    """What a jacket given member by member is."""
    grown = sum(1 for x in m.frame if x.growth > 0)
    filled = sum(1 for x in m.frame if x.filled)
    ends = sum(1 for _ in m.sensors())
    return (
        f"{len(m.frame)} members as imported"
        + (f" ({grown} with marine growth, {filled} filled with water)" if grown or filled else "")
        + f"; {ends} brace ends on a chord get the joints' sensors"
    )


JACKET = [
    _place(),
    Group(
        "Jacket",
        [
            Field("Legs", "legs"),
            Field("Leg radius at the seabed (m)", "base_radius"),
            Field("Leg radius at the top (m)", "top_radius"),
            Table(
                "levels",
                [Column("level z (m)", "")],
                float,
                "The bays' levels from the seabed up",
                2,
            ),
            Field("Leg D (m)", "leg_D"),
            Field("Leg t (mm)", "leg_t", 1e-3),
            Field("Brace D (m)", "brace_D"),
            Field("Brace t (mm)", "brace_t", 1e-3),
            Field("Braced bays", "braced_bays", tip="X braces in this many bays from the seabed"),
            Field("Elements per leg piece", "n_leg"),
            Field("Elements per brace", "n_brace", tip="Even: the diagonals of an X meet"),
            Field(
                "Superelement modes",
                "superelement",
                tip="0: frame members; 10 modes do for the joints' fatigue (CORAL patch 0173)",
            ),
            Field("Cd", "loads.Cd"),
            Field("Ca", "loads.Ca"),
        ],
        visible=lambda m: not m.frame,
    ),
    Group(
        "Jacket",
        [
            Note(_frame_note),
            Field("Elements per member", "frame_n", tip="SubDyn's NDiv"),
            Field(
                "Superelement modes",
                "superelement",
                tip="0: frame members; 10 modes do for the joints' fatigue (CORAL patch 0173)",
            ),
            Field("Cd", "loads.Cd", tip="For members without their own (HydroDyn's are kept)"),
            Field("Ca", "loads.Ca", tip="For members without their own (HydroDyn's are kept)"),
            Check(
                "Waves' pressure on the end faces",
                "loads.end_pressure",
                tip="HydroDyn's AxCp (CORAL's end_pressure)",
            ),
            Check(
                "Loads up to the still water level",
                "loads.wet_to_swl",
                tip="No stretching, as SeaState's WaveStMod 0 (CORAL's wet_to_swl)",
            ),
            Check(
                "Buoyancy of members in the soil",
                "loads.soil_buoyancy",
                tip="Off as HydroDyn: no buoyancy on pile stubs that reach into the seabed",
            ),
        ],
        visible=lambda m: bool(m.frame),
    ),
    Group(
        "Fatigue of the joints",
        [
            Check("Section forces at the braces' ends", "fatigue.sensors"),
            Choice("S-N curve", "fatigue.curve", ft.SN_TITLES),
            Field("Counted from (s)", "fatigue.from_time", tip="After the start's transient"),
            Choice(
                "SCFs",
                "fatigue.scf",
                {
                    "efthymiou": "Efthymiou, from each joint (DNV-RP-C203 App. B)",
                    "given": "Given, the same for every joint",
                },
            ),
            Field(
                "Chord-end fixity C",
                "fatigue.fixity",
                tip="0.5 - 1, typically 0.7 (DNV-RP-C203 Table B-1)",
                when=_efthymiou,
            ),
            Field(
                "Chord length L (m)",
                "fatigue.chord_length",
                tip="alpha = 2L/D; 0: the distance between the neighbouring nodes on the leg",
                when=_efthymiou,
            ),
            *(
                Field(
                    f"{side} SCF {name}",
                    f"fatigue.{side.lower()}.{key}",
                    tip=tip,
                    when=lambda m: m.fatigue.scf == "given",
                )
                for side in ("Chord", "Brace")
                for key, name, tip in (
                    ("AC", "axial crown", "Axial load at the crown"),
                    ("AS", "axial saddle", "Axial load at the saddle"),
                    ("MIP", "in-plane", "In-plane bending"),
                    ("MOP", "out-of-plane", "Out-of-plane bending"),
                )
            ),
            Note(
                lambda m: (
                    "Efthymiou: each brace's axial load classified K / X / Y at every "
                    "time from the run, the SCFs from the joint's geometry. Fatigue from a "
                    "run reads its output."
                    if _efthymiou(m)
                    else "Given SCFs: from a model of the joint, say. Fatigue from a run "
                    "reads its output."
                )
            ),
        ],
    ),
    Group(
        "Transition piece",
        [
            Field("Mass (t)", "tp_mass", 1000.0),
            Field("Height z (m)", "tp_z"),
            Field("Ixx (kg m²)", "tp_Ixx"),
            Field("Iyy (kg m²)", "tp_Iyy"),
            Field("Izz (kg m²)", "tp_Izz"),
        ],
    ),
    _tower(),
    *_rna(),
    _run(damping=[Field("Damping (%)", "damping"), Field("at (Hz)", "f_ref")]),
]

WEC = [
    _place(),
    Group(
        "Float",
        [
            Field("Water density (kg/m³)", "rho"),
            Field("Diameter (m)", "D"),
            Field("Draft (m)", "draft"),
            Field("Mass (kg)", "mass", tip="0: its displacement less the pretension"),
            Field("Ixx (kg m²)", "Ixx"),
            Field("Iyy (kg m²)", "Iyy"),
            Field("Izz (kg m²)", "Izz"),
            Choice("Hydrodynamics", "database", wc.HYDRO),
            Field("Lowest frequency (rad/s)", "w_min", when=lambda m: m.database == "panel"),
            Field("Highest frequency (rad/s)", "w_max", when=lambda m: m.database == "panel"),
            Field("Frequencies", "n_w", when=lambda m: m.database == "panel"),
            Field("Radiation memory (s)", "memory"),
            Field("Heave drag Cd", "Cd", tip="Quadratic, on the waterplane (0: none)"),
            Choice("Motion", "motion", wc.MOTIONS),
        ],
    ),
    Group(
        "Power take-off and tether",
        [
            Choice("PTO", "tuning", wc.TUNING),
            Field("Damping c (N s/m)", "pto_c", when=lambda m: not m.tuning),
            Field("Spring k (N/m)", "pto_k", when=lambda m: not m.tuning),
            Field("Tuned to T (s)", "tune_T", when=lambda m: bool(m.tuning)),
            Field("Force limit (N)", "F_max", tip="0: none"),
            Field("Tether k (N/m)", "tether_k", tip="0: no tether"),
            Field("Pretension (N)", "pretension"),
        ],
    ),
    _run(),
]

BOATS = [
    Group(
        "Water",
        [
            Field("Water depth (m)", "water_depth"),
            Field("Water density (kg/m³)", "rho"),
        ],
    ),
    Group(
        "Hull types",
        [
            Table(
                "hulls",
                [
                    Column("name", "name", text=True),
                    Column("database", "db", text=True),
                    Column("L (m)", "L"),
                    Column("B (m)", "B"),
                    Column("mass (t)", "mass", 1000.0),
                    Column("cog x", "cx"),
                    Column("cog z", "cz"),
                    Column("Ixx", "Ixx"),
                    Column("Iyy", "Iyy"),
                    Column("Izz", "Izz"),
                ],
                bt.HullType,
                "Each hull's database (the panel solver's .db), size, mass and inertia",
                1,
            )
        ],
    ),
    Group(
        "Boats",
        [
            Table(
                "boats",
                [
                    Column("name", "name", text=True),
                    Column("hull", "hull", text=True),
                    Column("x (m)", "x"),
                    Column("y (m)", "y"),
                    Column("heading (°)", "heading"),
                ],
                bt.Boat,
                "Each boat in its berth (heading: its bow from the x-axis)",
            )
        ],
    ),
    Group(
        "Ropes",
        [
            Field("EA (kN)", "EA", 1e3),
            Field("Slack (m)", "slack"),
            Field("Damping (ratio)", "zeta"),
            Field("Breaking load (kN)", "break_load", 1e3, "0: they hold"),
            Table(
                "ropes",
                [
                    Column("boat", "boat", text=True),
                    Column("along", "lx"),
                    Column("across", "ly"),
                    Column("height", "lz"),
                    Column("ground x", "gx"),
                    Column("y", "gy"),
                    Column("height", "gz"),
                    Column("floats", "floating", flag=True),
                ],
                bt.Rope,
                "From the boat (its axes) to the ground; floats: a pontoon's cleat",
            ),
        ],
    ),
    _run(
        damping=[
            Field("Radiation memory (s)", "memory"),
            Field("Kernels up to (rad/s)", "kernel_wmax"),
            Field("Statistics from (s)", "stats_from"),
        ]
    ),
]

FORMS = {"floating": FLOATING, "jacket": JACKET, "wec": WEC, "boats": BOATS}
