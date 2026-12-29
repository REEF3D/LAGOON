# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The keywords of CORAL's coral.txt, what each line says (no Qt).

CORAL reads one item per line: a keyword, for most items a name, then key-value
pairs in any order (``io/coral_input.h`` of REEF3D). This catalog describes each
keyword for the parts editor: its category, whether its second word names a new
object (a body, a section, ...) or refers to one, the words that follow at fixed
places (a joint's kind and bodies), its variants (``waves regular`` or
``jonswap``), and its options: key, how many values of what kind, required or not.
Options the catalog does not list stay in the line as they are ("more options").

Kinds of values: ``num`` (a number), ``int``, ``vec3`` (three numbers), ``nums``
(numbers up to ``count``), ``word``, ``words`` (the rest up to the next known key),
``counted`` (a count n, then n words), ``file``, ``flag`` (the key alone),
``choice`` (one of ``choices``), and the references ``body``, ``joint``,
``section``, ``member``, ``line_type``, ``soil``, ``rotor``, ``modal``, ``point``,
``shell``, ``line`` (a mooring line, or a pattern with * and ?),
``bodies``, ``members`` and ``shells`` (several), ``place`` (a body and the numbers
after it, a point on it), ``named`` (a new name and the numbers after it), ``end`` (a
spring's or mooring's end: a body and a point, or a mooring point), ``mesh`` (a panel
mesh: a file, or ``sphere``,
``cylinder``, ``box``, ``wigley`` and their numbers). An option's ``group`` puts it
in a part of the form of its own (the panel solver of a database, a PTO's
hydraulics, a rotor's aerodynamics, ...)::

    kw = KEYWORDS["member"]
    kw.category, kw.defines, [o.key for o in kw.options("")]
"""

from __future__ import annotations

from dataclasses import dataclass, field

RUN = "Run and waves"
BODIES = "Bodies and joints"
BEAMS = "Beams and soil"
HYDRO = "Hydro and moorings"
WIND = "Wind and rotor"
CATEGORIES = (RUN, BODIES, BEAMS, HYDRO, WIND)

#: the kinds of value that name another object of the model
REFERENCES = (
    "body",
    "joint",
    "section",
    "member",
    "line_type",
    "soil",
    "rotor",
    "modal",
    "point",
    "bodies",
    "members",
    "end",
    "shell",
    "shells",
    "line",
    "place",
)

#: CORAL's items whose second word is a name or a reference: their keys are searched
#: from the third word (io/coral_input.cpp, ``named``)
NAMED = {
    "body", "joint", "pto", "drive", "jforce", "spring", "linear6", "force", "drag",
    "roll_damping", "fk", "modal", "mooring", "morison", "section", "member",
    "superelement", "pile", "point_mass", "fluid_body", "fluid_member", "hydro", "point",
    "line_type", "wind_probe", "rotor", "controller", "strip_member", "beam_sensor",
    "member_sensor", "slam", "resistance", "seakeeping", "hull_slam", "wind_drag",
    "shell", "fluid_sheet", "hawser", "fender", "contact", "winch", "lifted", "transfer",
    "flywheel", "skirt_loss", "line_contact", "modal_damping", "passing_ship", "hull_flow",
    "hull_strips",
}  # fmt: skip


@dataclass
class Opt:
    """An option: ``key`` then its values (none for a flag)."""

    key: str
    label: str
    kind: str = "num"
    count: int = 0  # values of nums and words at most (0: any)
    required: bool = False
    choices: tuple[str, ...] = ()
    unit: str = ""
    tip: str = ""
    #: the group of the form it is shown in ("" the main one)
    group: str = ""
    #: not required with one of these keys (a spring's k with its EA_curve)
    instead: tuple[str, ...] = ()
    #: given as often as wanted (a shell's nodes; the form shows the first)
    repeat: bool = False

    @property
    def arity(self) -> int:
        """Values after the key (fixed kinds; -1: as many as fit)."""
        return {
            "flag": 0,
            "vec3": 3,
            "nums": -1,
            "words": -1,
            "counted": -1,
            "bodies": -1,
            "shells": -1,
            "place": -1,
            "named": -1,
            "members": -1,
            "end": -1,
            "mesh": -1,
        }.get(self.kind, 1)


@dataclass
class Pos:
    """A word at a fixed place of the line (1: right after the keyword)."""

    index: int
    label: str
    kind: str = "word"
    choices: tuple[str, ...] = ()
    required: bool = True


@dataclass
class Keyword:
    name: str
    category: str
    title: str
    #: the kind of object its second word names (None: not named)
    defines: str | None = None
    #: words at fixed places (beyond the name)
    positions: list[Pos] = field(default_factory=list)
    #: its options; with ``variant_at``: per variant (the word there; "" for a line
    #: whose word there is none of them)
    opts: list[Opt] = field(default_factory=list)
    variant_at: int = 0
    variants: dict[str, list[Opt]] = field(default_factory=dict)
    #: words at fixed places of a variant
    variant_positions: dict[str, list[Pos]] = field(default_factory=dict)
    #: the words of a new line (what "Add" writes)
    template: str = ""
    #: only once in a file
    single: bool = False

    @property
    def first_key(self) -> int:
        """The word from which CORAL searches the keys (2 after a name)."""
        return 2 if self.name in NAMED else 1

    def options(self, variant: str = "") -> list[Opt]:
        if self.variants:
            return self.opts + self.variants.get(variant, [])
        return self.opts

    def places(self, variant: str = "") -> list[Pos]:
        return self.positions + self.variant_positions.get(variant, [])

    def variant(self, words: list[str]) -> str:
        if not self.variants:
            return ""
        word = words[self.variant_at] if len(words) > self.variant_at else ""
        return word if word in self.variants else ""


V3 = "vec3"
_RAD = "Radiation and switches"
_PANEL = "Panel solver (the database computed)"
_DRIFT = "Drift and second order"
_EXC = "Excitation from the fluid"
_LOSS = "Losses and limits"
_CTRL = "Control"
_HYD = "Hydraulics"
_GEN = "Generator"
_DRIVE = "Masses and drivetrain"
_START = "Start and torque"
_AERO = "Aerodynamics"
_FLEX = "Pitch bearings and flexible blades"
#: the counts of numbers after the analytic panel meshes
MESHES = {"sphere": 3, "cylinder": 5, "box": 6, "wigley": 5}
_HYDRO_COEF = [
    Opt("Cd", "Drag coefficient Cd"),
    Opt("Ca", "Added mass coefficient Ca"),
    Opt("Cm", "Inertia coefficient Cm", tip="Default 1 + Ca"),
]
_LINE = [
    Opt("BA", "Axial damping BA", unit="N s"),
    Opt("CB", "Seabed friction CB"),
    Opt("Cdn", "Normal drag Cdn"),
    Opt("Cdt", "Tangential drag Cdt"),
    Opt("Can", "Normal added mass Can"),
    Opt("Cat", "Tangential added mass Cat"),
]


def _k(name, category, title, **kw) -> Keyword:
    return Keyword(name, category, title, **kw)


_LIST = [
    # ------------------------------------------------------------ run and waves
    _k(
        "time",
        RUN,
        "Time stepping",
        opts=[
            Opt("dt", "Time step", unit="s", required=True),
            Opt("end", "End time", unit="s", required=True),
            Opt("start", "Start time", unit="s"),
            Opt("rho_inf", "Numerical damping rho_inf", tip="Generalized-alpha (0.8)"),
            Opt("tol", "Newton tolerance"),
            Opt("full_newton", "Full Newton", "flag"),
        ],
        template="time dt 0.01 end 100",
        single=True,
    ),
    _k(
        "output",
        RUN,
        "Output",
        variant_at=1,
        variants={
            "dt": [
                Opt("dt", "Interval", unit="s", required=True),
                Opt("file", "File", "word", tip="Default coral.dat"),
                Opt("only", "Only the columns", "words", tip="Prefixes, or patterns with * ?"),
                Opt("model_time", "CORAL's own time", "flag"),
            ],
            "vtp": [],
        },
        variant_positions={"vtp": [Pos(2, "Interval (s)", "num")]},
        template="output dt 0.05",
    ),
    _k(
        "statistics",
        RUN,
        "Statistics of the outputs",
        positions=[Pos(1, "File", "file")],
        opts=[
            Opt("from", "From", unit="s"),
            Opt("every", "Written every", unit="s"),
            Opt("only", "Only the columns", "words"),
        ],
        template="statistics statistics.dat from 100",
    ),
    _k(
        "gravity",
        RUN,
        "Gravity",
        variant_at=1,
        variants={"off": [], "": []},
        variant_positions={"": [Pos(1, "gx", "num"), Pos(2, "gy", "num"), Pos(3, "gz", "num")]},
        template="gravity 0 0 -9.81",
        single=True,
    ),
    _k(
        "rho",
        RUN,
        "Water density",
        positions=[Pos(1, "Density (kg/m³)", "num")],
        template="rho 1025",
        single=True,
    ),
    _k("static", RUN, "Static equilibrium before the run", template="static", single=True),
    _k(
        "modes",
        RUN,
        "Modes (linear analysis)",
        positions=[Pos(1, "Number of modes", "int")],
        opts=[Opt("damped", "Damped", "flag")],
        template="modes 6",
        single=True,
    ),
    _k(
        "initial_pose",
        RUN,
        "Initial displacement of everything",
        opts=[
            Opt("offset", "Offset", V3, unit="m"),
            Opt("rpy", "Roll pitch yaw", V3, unit="deg"),
            Opt("about", "About the point", V3, unit="m"),
        ],
        template="initial_pose offset 0 0 0",
        single=True,
    ),
    _k(
        "waves",
        RUN,
        "Waves",
        variant_at=1,
        variants={
            "regular": [
                Opt("H", "Height H", unit="m", required=True),
                Opt("T", "Period T", unit="s", required=True),
                Opt("direction", "Direction", unit="deg"),
                Opt("phase", "Phase", unit="deg"),
            ],
            "component": [
                Opt("a", "Amplitude a", unit="m", required=True),
                Opt("w", "Frequency w", unit="rad/s", required=True),
                Opt("direction", "Direction", unit="deg"),
                Opt("phase", "Phase", unit="deg"),
            ],
            "jonswap": [
                Opt("Hs", "Significant height Hs", unit="m", required=True),
                Opt("Tp", "Peak period Tp", unit="s", required=True),
                Opt("gamma", "Peak enhancement gamma"),
                Opt("wmin", "Lowest frequency", unit="rad/s"),
                Opt("wmax", "Highest frequency", unit="rad/s"),
                Opt("n", "Components", "int"),
                Opt("seed", "Seed", "int"),
                Opt("direction", "Direction", unit="deg"),
                Opt("spread", "Spreading cos^s"),
            ],
            "pm": [
                Opt("Hs", "Significant height Hs", unit="m", required=True),
                Opt("Tp", "Peak period Tp", unit="s", required=True),
                Opt("wmin", "Lowest frequency", unit="rad/s"),
                Opt("wmax", "Highest frequency", unit="rad/s"),
                Opt("n", "Components", "int"),
                Opt("seed", "Seed", "int"),
                Opt("direction", "Direction", unit="deg"),
            ],
            "depth": [],
            "ramp": [],
        },
        variant_positions={
            "depth": [Pos(2, "Depth (m)", "num")],
            "ramp": [Pos(2, "Ramp (s)", "num")],
        },
        template="waves regular H 2 T 8",
    ),
    _k(
        "fluid_coupling",
        RUN,
        "Coupling to REEF3D's fluid",
        opts=[
            Opt("origin", "CORAL's origin in the REEF3D grid", V3, unit="m"),
            Opt("order", "Order in time", "int"),
            Opt("no_predictor", "No predictor", "flag"),
            Opt("record", "Journal file", "word"),
        ],
        template="fluid_coupling origin 0 0 0",
        single=True,
    ),
    _k(
        "fluid_kinematics",
        RUN,
        "Wave kinematics from REEF3D's fluid",
        opts=[Opt("order", "Order in time", "int")],
        template="fluid_kinematics",
        single=True,
    ),
    _k(
        "bathymetry",
        HYDRO,
        "Seabed of the mooring lines",
        variant_at=1,
        variants={"plane": [], "grid": [], "fluid": []},
        variant_positions={
            "plane": [
                Pos(2, "z0 (m)", "num"),
                Pos(3, "Slope x", "num", required=False),
                Pos(4, "Slope y", "num", required=False),
            ],
            "grid": [Pos(2, "Grid file", "file")],
        },
        template="bathymetry plane -50",
        single=True,
    ),
    # ------------------------------------------------------------ bodies and joints
    _k(
        "body",
        BODIES,
        "Rigid body",
        defines="body",
        opts=[
            Opt("mass", "Mass", unit="kg", required=True),
            Opt("inertia", "Inertia Ixx Iyy Izz [Ixy Ixz Iyz]", "nums", 6, unit="kg m²"),
            Opt("cog", "Centre of mass", V3, unit="m"),
            Opt("rpy", "Roll pitch yaw", V3, unit="deg"),
            Opt("velocity", "Velocity", V3, unit="m/s"),
            Opt("omega", "Angular velocity", V3, unit="rad/s"),
            Opt("offset", "Start offset", V3, unit="m", tip="E.g. for a decay test"),
        ],
        template="body {name} mass 1000 inertia 100 100 100 cog 0 0 0",
    ),
    _k(
        "point_mass",
        BODIES,
        "Mass added to a body",
        positions=[Pos(1, "Body", "body")],
        opts=[
            Opt("mass", "Mass", unit="kg", required=True),
            Opt("inertia", "Inertia", V3, unit="kg m²"),
            Opt("at", "At the point", V3, unit="m"),
        ],
        template="point_mass {body} mass 100",
    ),
    _k(
        "shape",
        BODIES,
        "Surface of a body (STL) for the output",
        positions=[Pos(1, "Body", "body")],
        opts=[
            Opt("stl", "STL file", "file", required=True),
            Opt("at", "At", V3, unit="m"),
            Opt("rotz", "Turned about z", unit="deg"),
            Opt("scale", "Scale"),
        ],
        template="shape {body} stl body.stl",
    ),
    _k(
        "joint",
        BODIES,
        "Joint",
        defines="joint",
        positions=[
            Pos(
                2,
                "Kind",
                "choice",
                ("fixed", "spherical", "revolute", "prismatic", "cylindrical", "planar"),
            ),
            Pos(3, "Body a", "body"),
            Pos(4, "Body b", "body"),
        ],
        opts=[
            Opt("point", "Point", V3, unit="m", required=True),
            Opt("axis", "Axis", V3),
        ],
        template="joint {name} fixed ground {body} point 0 0 0",
    ),
    _k(
        "spring",
        BODIES,
        "Spring and damper between two points",
        defines="load",
        opts=[
            Opt("a", "End a: body", "end", required=True),
            Opt("b", "End b: body", "end", required=True),
            Opt("k", "Stiffness", unit="N/m", required=True, instead=("EA_curve",)),
            Opt("EA_curve", "Table of strain and tension", "file", tip="Instead of k"),
            Opt("c", "Damping", unit="N s/m"),
            Opt("L0", "Unstretched length", unit="m"),
            Opt("T0", "Pretension", unit="N"),
            Opt("tension_only", "Tension only (a rope)", "flag"),
            Opt("break_tension", "Breaks at", unit="N"),
        ],
        template="spring {name} a ground 0 0 -10 b {body} 0 0 0 k 1e5",
    ),
    _k(
        "linear6",
        BODIES,
        "Linear 6-DOF spring and damper",
        defines="load",
        opts=[
            Opt("body", "Body", "body", required=True),
            Opt("point", "Point", V3, unit="m", required=True),
            Opt("k", "Stiffness k1..k6", "nums", 6),
            Opt("c", "Damping c1..c6", "nums", 6),
        ],
        template="linear6 {name} body {body} point 0 0 0 k 0 0 0 0 0 0",
    ),
    _k(
        "force",
        BODIES,
        "Constant force and moment",
        defines="load",
        opts=[
            Opt("body", "Body", "body", required=True),
            Opt("point", "Point", V3, unit="m"),
            Opt("F", "Force", V3, unit="N"),
            Opt("M", "Moment", V3, unit="N m"),
            Opt("ramp", "Ramp", unit="s"),
            Opt("until", "Released at", unit="s"),
        ],
        template="force {name} body {body} F 0 0 0",
    ),
    _k(
        "drive",
        BODIES,
        "Prescribed joint motion",
        defines="load",
        opts=[
            Opt("joint", "Joint", "joint", required=True),
            Opt("sine", "Sine: amplitude period", "nums", 2),
            Opt("phase", "Phase", unit="deg"),
            Opt("file", "Table t q", "file"),
            Opt("scale", "Scale"),
            Opt("periodic", "Periodic", "flag"),
            Opt("ramp", "Ramp", unit="s"),
            Opt("q0", "Offset q0"),
            Opt("rotational", "Rotational (deg)", "flag"),
            Opt("k", "Stiffness"),
            Opt("c", "Damping"),
        ],
        template="drive {name} joint {joint} sine 0.1 5",
    ),
    _k(
        "jforce",
        BODIES,
        "Prescribed joint force",
        defines="load",
        opts=[
            Opt("joint", "Joint", "joint", required=True),
            Opt("file", "Table t F", "file", required=True),
            Opt("scale", "Scale"),
            Opt("ramp", "Ramp", unit="s"),
            Opt("periodic", "Periodic", "flag"),
            Opt("rotational", "Torque", "flag"),
        ],
        template="jforce {name} joint {joint} file force.dat",
    ),
    _k(
        "pto",
        BODIES,
        "Power take-off",
        defines="load",
        opts=[
            Opt("joint", "In the joint", "joint", required=True, instead=("a",)),
            Opt("rotational", "Rotational", "flag"),
            Opt("a", "Or end a: body", "end"),
            Opt("b", "End b: body", "end"),
            Opt("k", "Stiffness"),
            Opt("c", "Damping"),
            Opt("q0", "Neutral position"),
            Opt("F0", "Preload"),
            Opt("coulomb", "Coulomb friction", group=_LOSS),
            Opt("v_eps", "Friction regularisation", group=_LOSS),
            Opt("c_loss", "Loss damping", group=_LOSS),
            Opt("coulomb_loss", "Loss friction", group=_LOSS),
            Opt("F_max", "Force limit", group=_LOSS),
            Opt("P_max", "Power limit", unit="W", group=_LOSS),
            Opt("stops", "End stops: qmin qmax k [c]", "nums", 4, group=_LOSS),
            Opt("latching", "Latching: hold, c [k]", "nums", 3, group=_CTRL),
            Opt("declutching", "Declutching: hold", unit="s", group=_CTRL),
            Opt("tune", "Tuned", "choice", choices=("passive", "reactive"), group=_CTRL),
            Opt("T", "Tuned to the period", unit="s", group=_CTRL),
            Opt("schedule", "Force schedule", "file", group=_CTRL),
            Opt("user", "User controller library", "file", group=_CTRL),
            Opt("hydraulic", "Hydraulic PTO", "flag", group=_HYD),
            Opt("A_a", "Cap-side area", unit="m²", group=_HYD),
            Opt("A_b", "Rod-side area", unit="m²", group=_HYD),
            Opt("V_a0", "Cap-side volume", unit="m³", group=_HYD),
            Opt("V_b0", "Rod-side volume", unit="m³", group=_HYD),
            Opt("A_v", "Valve area", unit="m²", group=_HYD),
            Opt("V_hp", "HP accumulator", unit="m³", group=_HYD),
            Opt("p_hp_pre", "HP precharge", unit="Pa", group=_HYD),
            Opt("V_lp", "LP accumulator", unit="m³", group=_HYD),
            Opt("p_lp_pre", "LP precharge", unit="Pa", group=_HYD),
            Opt("D", "Motor displacement", unit="m³/rad", group=_HYD),
            Opt("J", "Shaft inertia", unit="kg m²", group=_HYD),
            Opt("b_gen", "Generator damping", unit="N m s", group=_HYD),
            Opt("T_max", "Generator torque limit", unit="N m", group=_HYD),
            Opt("p_relief", "Relief pressure", unit="Pa", group=_HYD),
            Opt("generator", "Generator", "choice", choices=("ideal", "map", "pmsg"), group=_GEN),
            Opt("eta", "Efficiency", group=_GEN),
            Opt("kt", "Torque constant", group=_GEN),
            Opt("R", "Winding resistance", unit="Ohm", group=_GEN),
            Opt("ratio", "Gear ratio", group=_GEN),
            Opt("eta_gear", "Gear efficiency", group=_GEN),
            Opt("eta_conv", "Converter efficiency", group=_GEN),
        ],
        template="pto {name} joint {joint} c 1e5",
    ),
    _k(
        "drag",
        BODIES,
        "Quadratic drag of a body",
        defines="load",
        opts=[
            Opt("body", "Body", "body", required=True),
            Opt("point", "Point", V3, unit="m"),
            Opt("Q", "Q1..Q6", "nums", 6),
            Opt("Cd", "Cd"),
            Opt("area", "Area", unit="m²"),
            Opt("axis", "Axis", V3),
            Opt("rho", "Density", unit="kg/m³"),
        ],
        template="drag {name} body {body} Cd 1 area 1",
    ),
    _k(
        "modal",
        BODIES,
        "Flexible modes as coordinates",
        defines="modal",
        opts=[
            Opt("file", "Mode shapes", "file"),
            Opt("modes", "Modes", "nums", 20),
            Opt("beam", "Beam: mass EI length", "nums", 3),
            Opt("zeta", "Damping ratios", "nums", 20),
        ],
        template="modal {name} beam 1e6 1e10 100 modes 2",
    ),
    # ------------------------------------------------------------ beams and soil
    _k(
        "section",
        BEAMS,
        "Beam section",
        defines="section",
        variant_at=2,
        variants={
            "tube": [
                Opt("D", "Diameter", unit="m", required=True),
                Opt("t", "Wall", unit="m", required=True),
                Opt("E", "Young's modulus", unit="Pa", required=True),
                Opt("G", "Shear modulus", unit="Pa", required=True),
                Opt("rho", "Density", unit="kg/m³", required=True),
            ],
            "": [
                Opt("EA", "EA", unit="N", required=True),
                Opt("EIy", "EIy", unit="N m²", required=True),
                Opt("EIz", "EIz", unit="N m²", required=True),
                Opt("GJ", "GJ", unit="N m²", required=True),
                Opt("m", "Mass per length", unit="kg/m", required=True),
                Opt("GAy", "GAy", unit="N"),
                Opt("GAz", "GAz", unit="N"),
                Opt("rIx", "rIx", unit="kg m"),
                Opt("rIy", "rIy", unit="kg m"),
                Opt("rIz", "rIz", unit="kg m"),
                Opt("D", "Diameter (drawing, loads)", unit="m"),
            ],
        },
        template="section {name} tube D 1 t 0.02 E 2.1e11 G 8.08e10 rho 7850",
    ),
    _k(
        "member",
        BEAMS,
        "Beam member (frame elements)",
        defines="member",
        opts=[
            Opt("p1", "First point", V3, unit="m", required=True),
            Opt("p2", "Second point", V3, unit="m", required=True),
            Opt("n", "Elements", "int", required=True),
            Opt("section", "Section", "section", required=True),
            Opt("section2", "Section at the second point", "section"),
            Opt("orient", "Orientation (local y)", V3),
            Opt("beta", "Stiffness damping beta", unit="s"),
            Opt("end1", "First end on", "body"),
            Opt("end2", "Second end on", "body"),
        ],
        template="member {name} p1 0 0 -10 p2 0 0 0 n 4 section {section}",
    ),
    _k(
        "superelement",
        BEAMS,
        "Superelement of members (Craig-Bampton)",
        defines="superelement",
        opts=[
            Opt("members", "Members", "members", required=True),
            Opt("modes", "Modes", "int"),
            Opt("zeta", "Modal damping ratio"),
            Opt("beta", "Interface damping beta", unit="s"),
        ],
        template="superelement {name} members {member} modes 10",
    ),
    _k(
        "soil",
        BEAMS,
        "Soil",
        defines="soil",
        opts=[Opt("mudline", "Mudline z", unit="m", required=True)],
        template="soil {name} mudline -30",
    ),
    _k(
        "soil_layer",
        BEAMS,
        "Soil layer",
        positions=[Pos(1, "Soil", "soil"), Pos(2, "Kind", "choice", ("sand", "clay", "linear"))],
        variant_at=2,
        opts=[
            Opt("top", "Top depth", unit="m", required=True),
            Opt("bottom", "Bottom depth", unit="m", required=True),
        ],
        variants={
            "sand": [
                Opt("phi", "Friction angle", unit="deg", required=True),
                Opt("k", "Subgrade modulus", unit="N/m³", required=True),
                Opt("gamma", "Submerged unit weight", unit="N/m³"),
                Opt("cyclic", "Cyclic", "flag"),
            ],
            "clay": [
                Opt("su", "Shear strength", unit="Pa", required=True),
                Opt("su_bottom", "Shear strength at the bottom", unit="Pa"),
                Opt("gamma", "Submerged unit weight", unit="N/m³"),
                Opt("eps50", "eps50"),
                Opt("J", "J"),
                Opt("cyclic", "Cyclic", "flag"),
            ],
            "linear": [
                Opt("kh", "Lateral stiffness", unit="N/m²", required=True),
                Opt("kv", "Axial stiffness", unit="N/m²"),
                Opt("kq", "Tip stiffness", unit="N/m"),
            ],
        },
        template="soil_layer {soil} sand top 0 bottom 40 phi 35 k 2.2e7",
    ),
    _k(
        "pile",
        BEAMS,
        "Pile in the soil (p-y, t-z, Q-z springs)",
        positions=[Pos(1, "Member", "member")],
        opts=[
            Opt("soil", "Soil", "soil", required=True),
            Opt("D", "Diameter", unit="m", required=True),
            Opt("py", "p-y", "flag"),
            Opt("tz", "t-z", "flag"),
            Opt("qz", "Q-z", "flag"),
            Opt("linear", "Linear", "flag"),
        ],
        template="pile {member} soil {soil} D 6",
    ),
    _k(
        "member_sensor",
        BEAMS,
        "Section forces at a member's end",
        defines="sensor",
        opts=[
            Opt("member", "Member", "member", required=True),
            Opt("end", "End", "choice", choices=("a", "b")),
            Opt("static_correction", "Static correction", "choice", choices=("on", "off")),
        ],
        template="member_sensor {name} member {member} end a",
    ),
    _k(
        "beam_sensor",
        BEAMS,
        "Loads of a beam element",
        defines="sensor",
        opts=[Opt("element", "Element (<member>.e<k>)", "word", required=True)],
        template="beam_sensor {name} element {member}.e0",
    ),
    # ------------------------------------------------------------ hydro and moorings
    _k(
        "hydro",
        HYDRO,
        "Hydrodynamic database (potential flow)",
        defines="load",
        opts=[
            Opt("bodies", "Bodies", "bodies", required=True),
            Opt("file", "Database", "file"),
            Opt("wamit", "WAMIT root", "file"),
            Opt("ulen", "WAMIT length scale", unit="m"),
            Opt("at", "Placed at", V3, unit="m"),
            Opt("rotz", "Turned about z", unit="deg"),
            Opt("state_space", "State space radiation", "flag", group=_RAD),
            Opt("memory", "Memory: length, interval", "nums", 2, unit="s", group=_RAD),
            Opt("no_radiation", "No radiation", "flag", group=_RAD),
            Opt("no_excitation", "No excitation", "flag", group=_RAD),
            Opt("no_hydrostatics", "No hydrostatics", "flag", group=_RAD),
            Opt("no_buoyancy", "No buoyancy", "flag", group=_RAD),
            Opt(
                "panel",
                "Mesh",
                "mesh",
                group=_PANEL,
                tip="A .gdf, .dat or .stl file, or sphere R n m, cylinder R draft n m nr, "
                "box Lx Ly draft nx ny nz, wigley L B T nx nz (one 'panel' per body)",
            ),
            Opt(
                "frequencies",
                "Frequencies: lowest, highest, number",
                "nums",
                3,
                unit="rad/s",
                group=_PANEL,
            ),
            Opt("headings", "Headings", "nums", unit="deg", group=_PANEL),
            Opt("depth", "Water depth (<= 0: infinite)", unit="m", group=_PANEL),
            Opt("lid", "Lid against irregular frequencies", "flag", group=_PANEL),
            Opt("save", "Save the database as", "word", group=_PANEL),
            Opt("vtk", "Mesh as VTK", "word", group=_PANEL),
            Opt("interaction", "Interaction of copies of body 1", "flag", group=_PANEL),
            Opt("drift", "Mean drift: body", "choice", choices=("fixed", "free"), group=_DRIFT),
            Opt(
                "drift_method",
                "Drift method",
                "choice",
                choices=("far", "near", "both", "control", "all"),
                group=_DRIFT,
            ),
            Opt("qtf", "Difference-frequency QTF", "flag", group=_DRIFT),
            Opt("qtf_potential", "QTF with the second-order potential", "flag", group=_DRIFT),
            Opt("qtf_sum", "Sum-frequency QTF up to", unit="rad/s", group=_DRIFT),
            Opt(
                "slow_drift",
                "Slow drift in time",
                "choice",
                choices=("mean", "newman", "qtf", "qtf_mean"),
                group=_DRIFT,
            ),
            Opt("drift_damping", "Wave drift damping", "flag", group=_DRIFT),
            Opt("sum_frequency", "Sum-frequency force", "flag", group=_DRIFT),
            Opt("current", "Current: speed, towards", "nums", 2, group=_DRIFT),
            Opt(
                "excitation",
                "Excitation from",
                "choice",
                choices=("fluid",),
                group=_EXC,
                tip="The sampled fluid (fluid_kinematics) or CORAL's waves at points",
            ),
            Opt("harmonics", "Heading harmonics", "choice", choices=("1", "2"), group=_EXC),
            Opt("heading", "Or one heading", unit="deg", group=_EXC),
            Opt("lag", "Lag", unit="s", group=_EXC),
            Opt("sample_depth", "Velocity sampled at z", unit="m", group=_EXC),
            Opt("stencil", "Gradient stencil", unit="m", group=_EXC),
            Opt("kernel_dt", "Kernel interval", unit="s", group=_EXC),
            Opt("kernel_tol", "Kernel tail", group=_EXC),
            Opt("kernel_wmax", "Kernel tapered up to", unit="rad/s", group=_EXC),
            Opt("drift_tau", "Drift kernels cut at", unit="s", group=_EXC),
            Opt("course", "Course of a ship", unit="deg", group=_EXC),
        ],
        template="hydro {name} file hull.db bodies {body}",
    ),
    _k(
        "morison",
        HYDRO,
        "Morison loads",
        defines="load",
        opts=[
            Opt("body", "On the body", "body"),
            Opt("member", "Or on the member", "member"),
            Opt("p1", "First point", V3, unit="m"),
            Opt("p2", "Second point", V3, unit="m"),
            Opt("D", "Diameter", unit="m"),
            *_HYDRO_COEF,
            Opt("n", "Strips", "int"),
            Opt("current", "Current", V3, unit="m/s"),
            Opt(
                "model",
                "Load model",
                "choice",
                choices=("morison", "lagrangian", "extended", "rainey", "kf"),
            ),
            Opt("no_buoyancy", "No buoyancy", "flag"),
            Opt("wall_pressure", "Buoyancy on the wall and the end faces", "flag"),
            Opt(
                "end_pressure",
                "Waves' pressure on the end faces",
                "flag",
                tip="With Archimedes' buoyancy (HydroDyn's AxCp); wall_pressure has it too",
            ),
            Opt("Cp_end", "End-face pressure factor", tip="HydroDyn's AxCp (1)"),
            Opt(
                "wet_to_swl",
                "Loads up to the still water level",
                "flag",
                tip="No stretching, as HydroDyn's WaveStMod 0",
            ),
            Opt("seabed", "Seabed: no load below", unit="m"),
            Opt("flooded", "Flooded: inner diameter", unit="m"),
            Opt("step", "Gradient stencil", unit="m"),
            Opt("plane", "2D fluid", "flag"),
        ],
        template="morison {name} member {member} Cd 1 Ca 1",
    ),
    _k(
        "strip_member",
        HYDRO,
        "Strip member of a floater (buoyancy and Morison)",
        defines="load",
        opts=[
            Opt("body", "Body", "body", required=True),
            Opt("p1", "First point", V3, unit="m", required=True),
            Opt("p2", "Second point", V3, unit="m", required=True),
            Opt("D", "Diameter", unit="m", required=True),
            *_HYDRO_COEF,
            Opt("n", "Strips", "int"),
            Opt("end1", "Closed first end", "flag"),
            Opt("end2", "Closed second end", "flag"),
            Opt("Ca_end", "End added mass Ca_end"),
            Opt("Cd_end", "End drag Cd_end"),
            Opt("drag_only", "Drag only", "flag"),
            Opt("no_buoyancy", "No buoyancy", "flag"),
        ],
        template="strip_member {name} body {body} p1 0 0 -10 p2 0 0 2 D 2 Cd 1 Ca 1 end1",
    ),
    _k(
        "slam",
        HYDRO,
        "Slamming of breaking waves on a member",
        defines="load",
        opts=[
            Opt("member", "Member", "member", required=True),
            Opt("D", "Diameter", unit="m"),
            Opt("model", "Model", "choice", choices=("wo", "goda", "cw", "custom")),
            Opt("lambda", "Curling factor"),
            Opt("trigger", "Trigger", "choice", choices=("breaking", "kinematic", "time")),
            Opt("period", "Wave period", unit="s"),
            Opt("at", "Impact times", "nums", unit="s"),
            Opt("eta", "Breaking crest", unit="m"),
            Opt("n", "Strips", "int"),
        ],
        template="slam {name} member {member}",
    ),
    _k(
        "roll_damping",
        HYDRO,
        "Viscous roll damping",
        defines="load",
        opts=[
            Opt("body", "Body", "body", required=True),
            Opt("linear", "Linear B1", unit="N m s"),
            Opt("quadratic", "Quadratic B2", unit="N m s²"),
        ],
        template="roll_damping {name} body {body} linear 0 quadratic 0",
    ),
    _k(
        "fk",
        HYDRO,
        "Nonlinear Froude-Krylov and hydrostatics on a mesh",
        defines="load",
        opts=[
            Opt("body", "Body", "body", required=True),
            Opt("mesh", "Mesh", "file", required=True),
            Opt("scale", "Scale"),
            Opt("at", "At", V3, unit="m"),
        ],
        template="fk {name} body {body} mesh hull.stl",
    ),
    _k(
        "hull_slam",
        HYDRO,
        "Slamming on a hull mesh",
        defines="load",
        opts=[
            Opt("body", "Body", "body", required=True),
            Opt("mesh", "Mesh", "file", required=True),
            Opt("scale", "Scale"),
            Opt("at", "At", V3, unit="m"),
        ],
        template="hull_slam {name} body {body} mesh hull.stl",
    ),
    _k(
        "line_type",
        HYDRO,
        "Mooring line type",
        defines="line_type",
        opts=[
            Opt("d", "Diameter", unit="m", required=True),
            Opt("mass", "Mass per length", unit="kg/m", required=True),
            Opt("EA", "EA", unit="N"),
            Opt("EA_curve", "EA curve", "file"),
            *_LINE,
            Opt("EI", "EI", unit="N m²"),
            Opt("kb", "Seabed stiffness", unit="Pa/m"),
            Opt("cb", "Seabed damping", unit="Pa s/m"),
        ],
        template="line_type {name} d 0.1 mass 50 EA 5e8 Cdn 1.2 Can 1",
    ),
    _k(
        "mooring",
        HYDRO,
        "Mooring line",
        defines="load",
        positions=[Pos(2, "Model", "choice", ("quasi_static", "dynamic"))],
        opts=[
            Opt("a", "End a: body", "end", required=True),
            Opt("b", "End b: body", "end", required=True),
            Opt("type", "Line type", "line_type"),
            Opt("L", "Length", unit="m", required=True, instead=("pretension", "section")),
            Opt("d", "Diameter", unit="m", required=True, instead=("type", "section")),
            Opt("mass", "Mass per length", unit="kg/m", required=True, instead=("type", "section")),
            Opt("EA", "EA", unit="N", required=True, instead=("type", "section", "EA_curve")),
            Opt("nseg", "Segments", "int"),
            Opt("seabed", "Seabed z", unit="m"),
            Opt("no_seabed", "No seabed", "flag"),
            Opt("pretension", "Pretension (L solved)", unit="N"),
            Opt("break_tension", "Breaks at", unit="N"),
            *_LINE,
        ],
        template="mooring {name} dynamic a ground 300 0 -50 b {body} 10 0 -10 type {line_type} "
        "L 310 nseg 20",
    ),
    _k(
        "point",
        HYDRO,
        "Mooring point (node, clump weight, buoy)",
        defines="point",
        positions=[Pos(2, "x (m)", "num"), Pos(3, "y (m)", "num"), Pos(4, "z (m)", "num")],
        opts=[
            Opt("mass", "Mass", unit="kg"),
            Opt("volume", "Volume", unit="m³"),
            Opt("CdA", "Drag area", unit="m²"),
            Opt("Ca", "Added mass Ca"),
            Opt("radius", "Contact radius", unit="m"),
            Opt("seabed", "Seabed z", unit="m"),
        ],
        template="point {name} 100 0 -40 mass 1000",
    ),
    _k(
        "fluid_body",
        HYDRO,
        "Body driven by REEF3D's fluid",
        positions=[Pos(1, "Body", "body")],
        opts=[
            Opt("n", "REEF3D body number", "int"),
            Opt("own_mass", "CORAL's mass", "flag"),
            Opt("added_mass", "Artificial added mass", "nums", 6),
            Opt("one_way", "One way", "flag"),
        ],
        template="fluid_body {body}",
    ),
    _k(
        "fluid_member",
        HYDRO,
        "Member loads from REEF3D's fluid",
        defines="load",
        opts=[
            Opt("member", "Member", "member", required=True),
            Opt("n", "REEF3D body number", "int"),
            Opt("strips", "Strips", "int"),
            Opt("order", "Order in time", "int"),
            Opt("excitation", "Without the start's loads", "flag"),
        ],
        template="fluid_member {name} member {member}",
    ),
    _k(
        "resistance",
        HYDRO,
        "Calm-water wave resistance (panel method)",
        defines="study",
        template="resistance {name} panel hull.gdf froude 0.2 0.3",
    ),
    _k(
        "seakeeping",
        HYDRO,
        "Seakeeping with forward speed (panel method)",
        defines="study",
        template="seakeeping {name} panel hull.gdf froude 0.2 wavelengths 0.5 2 10",
    ),
    # ------------------------------------------------------------ wind and rotor
    _k(
        "rho_air",
        WIND,
        "Air density",
        positions=[Pos(1, "Density (kg/m³)", "num")],
        template="rho_air 1.225",
        single=True,
    ),
    _k(
        "wind",
        WIND,
        "Wind",
        variant_at=1,
        variants={
            "steady": [
                Opt("U", "Speed U", unit="m/s", required=True),
                Opt("z_ref", "At the height", unit="m"),
                Opt("direction", "Direction", unit="deg"),
                Opt("shear", "Shear exponent"),
                Opt("log", "Roughness z0", unit="m"),
                Opt("veer", "Veer", unit="deg/m"),
                Opt("origin", "Hub position x y", "nums", 2, unit="m"),
                Opt("ramp", "Ramp", unit="s"),
            ],
            "file": [
                Opt("z_ref", "At the height", unit="m"),
                Opt("shear", "Shear exponent"),
                Opt("origin", "Hub position x y", "nums", 2, unit="m"),
                Opt("ramp", "Ramp", unit="s"),
            ],
            "iec": [
                Opt("z_hub", "Hub height", unit="m", required=True),
                Opt("D", "Rotor diameter", unit="m", required=True),
            ],
            "event": [Opt("t0", "Start", unit="s", required=True)],
            "turbulence": [
                Opt("ny", "Grid points y", "int"),
                Opt("nz", "Grid points z", "int"),
                Opt("width", "Width", unit="m"),
                Opt("height", "Height", unit="m"),
                Opt("T", "Duration", unit="s"),
                Opt("dt", "Interval", unit="s"),
                Opt("seed", "Seed", "int"),
                Opt("write", "Write a TurbSim file", "word"),
            ],
            "turbsim": [
                Opt("direction", "Direction", unit="deg"),
                Opt("origin", "Origin x y", "nums", 2, unit="m"),
                Opt("x0", "x0", unit="m"),
            ],
        },
        variant_positions={
            "file": [Pos(2, "Wind file", "file")],
            "iec": [
                Pos(2, "Wind class", "choice", ("I", "II", "III")),
                Pos(3, "Turbulence category", "choice", ("A+", "A", "B", "C")),
            ],
            "event": [
                Pos(
                    2,
                    "Event",
                    "choice",
                    (
                        "eog",
                        "edc+",
                        "edc-",
                        "ecd+",
                        "ecd-",
                        "ews_v+",
                        "ews_v-",
                        "ews_h+",
                        "ews_h-",
                    ),  # fmt: skip
                )
            ],
            "turbulence": [Pos(2, "Spectrum", "choice", ("kaimal",))],
            "turbsim": [Pos(2, "TurbSim file", "file")],
        },
        template="wind steady U 11 z_ref 150 shear 0.14",
    ),
    _k(
        "wake",
        WIND,
        "Wakes of the rotors",
        opts=[
            Opt("k", "Growth rate k"),
            Opt("TI", "Ambient turbulence intensity"),
            Opt("sum", "Sum of the deficits", "choice", choices=("linear", "rss")),
            Opt("startup", "Grow from the start", "flag"),
            Opt("length", "Followed over (diameters)"),
        ],
        template="wake TI 0.06",
        single=True,
    ),
    _k(
        "rotor",
        WIND,
        "Wind turbine rotor (blade element momentum)",
        defines="rotor",
        opts=[
            Opt("hub", "Hub centre", V3, unit="m", required=True),
            Opt("axis", "Shaft axis (downwind)", V3, required=True),
            Opt("R_hub", "Hub radius", unit="m", required=True),
            Opt("blade", "AeroDyn blade file", "file", required=True),
            Opt("airfoils", "Airfoils: n then the files", "counted", required=True),
            Opt("blades", "Blades", "int"),
            Opt("precone", "Precone", unit="deg"),
            Opt("azimuth", "Start azimuth", unit="deg"),
            Opt("ccw", "Counterclockwise", "flag"),
            Opt("nacelle", "On the body", "body"),
            Opt("tower", "Tower: base, top, D base, D top", "nums", 8, unit="m"),
            Opt("tower_body", "Tower on the body", "body"),
            Opt("structure", "ElastoDyn blade file", "file", group=_DRIVE),
            Opt("hub_mass", "Hub mass", unit="kg", group=_DRIVE),
            Opt("hub_inertia", "Hub inertia [across]", "nums", 2, unit="kg m²", group=_DRIVE),
            Opt("gearbox", "Gearbox ratio", group=_DRIVE),
            Opt("gen_inertia", "Generator inertia (HSS)", unit="kg m²", group=_DRIVE),
            Opt("shaft", "Shaft torsion: k, c", "nums", 2, group=_DRIVE),
            Opt("efficiency", "Efficiency", group=_DRIVE),
            Opt("rpm", "Start speed", unit="rpm", group=_START),
            Opt("pitch", "Pitch", unit="deg", group=_START),
            Opt("pitch_file", "Pitch table t deg", "file", group=_START),
            Opt(
                "generator",
                "Generator torque law",
                "words",
                group=_START,
                tip="none | constant <T> | slip <slope> <rpm_sync> | k_omega2 <K> [<T_max>]",
            ),
            Opt("no_skew", "No skewed wake", "flag", group=_AERO),
            Opt(
                "skew_no_loss",
                "Skew correction without the tip loss",
                "flag",
                group=_AERO,
                tip="As AeroDyn's BEM_Mod 1 (default: times F, as BEM_Mod 2)",
            ),
            Opt("no_tip_loss", "No tip loss", "flag", group=_AERO),
            Opt("no_hub_loss", "No hub loss", "flag", group=_AERO),
            Opt("no_tangential", "No tangential induction", "flag", group=_AERO),
            Opt("no_induction", "No induction", "flag", group=_AERO),
            Opt("no_drag_induction", "No drag in the induction", "flag", group=_AERO),
            Opt("dynamic_inflow", "Dynamic inflow (Øye)", "flag", group=_AERO),
            Opt("di_tau1", "Dynamic inflow tau1", unit="s", group=_AERO),
            Opt("di_k", "Dynamic inflow k", group=_AERO),
            Opt("dynamic_stall", "Dynamic stall", "choice", choices=("oye", "hgm"), group=_AERO),
            Opt("ds_T_f0", "Stall T_f0", group=_AERO),
            Opt("ds_T_p", "Stall T_p", group=_AERO),
            Opt("pitch_joints", "Pitch bearings with actuators", "flag", group=_FLEX),
            Opt("pitch_freq", "Actuator frequency", unit="Hz", group=_FLEX),
            Opt("pitch_zeta", "Actuator damping", group=_FLEX),
            Opt("pitch_ki", "Actuator integral gain", group=_FLEX),
            Opt("blade_elements", "Flexible blades: elements", "int", group=_FLEX),
            Opt("blade_beta", "Blade damping beta", unit="s", group=_FLEX),
            Opt("ea_per_mass", "EA per mass", group=_FLEX),
            Opt("gj_factor", "GJ / EI_flap", group=_FLEX),
        ],
        template="rotor {name} hub 0 0 150 axis 1 0 0 R_hub 3 blade blade.dat airfoils 1 af.dat",
    ),
    _k(
        "controller",
        WIND,
        "Wind turbine controller (torque and pitch)",
        defines="controller",
        opts=[
            Opt("rotor", "Rotor", "rotor", required=True),
            Opt("tune", "Tune the gains", "flag"),
            Opt("P_rated", "Rated mechanical power", unit="W"),
            Opt("P_electrical", "Rated electrical power", unit="W"),
            Opt("rpm_rated", "Rated rotor speed", unit="rpm"),
            Opt("K", "Torque constant K", unit="N m s²"),
            Opt("KP", "Pitch gain KP", unit="s"),
            Opt("KI", "Pitch gain KI"),
            Opt("theta_K", "Gain scheduling angle", unit="deg"),
            Opt("floating", "Floating feedback", "flag"),
        ],
        template="controller {name} rotor {rotor} tune P_electrical 15e6 rpm_rated 7.56",
    ),
    _k(
        "wind_probe",
        WIND,
        "Wind probe",
        defines="sensor",
        positions=[Pos(2, "x (m)", "num"), Pos(3, "y (m)", "num"), Pos(4, "z (m)", "num")],
        opts=[Opt("body", "On the body", "body")],
        template="wind_probe {name} 0 0 150",
    ),
    _k(
        "wind_drag",
        WIND,
        "Wind drag on members (a tower)",
        defines="load",
        opts=[
            Opt("member", "On the member (the key again for more)", "member", required=True),
            Opt("Cd", "Drag coefficient", tip="1 if not given"),
            Opt("D", "Diameter", unit="m", tip="The section's if not given"),
            Opt("table", "Table: rows, then z D Cd per row", "nums", tip="As AeroDyn's tower"),
            Opt("n", "Strips per element", "int"),
        ],
        template="wind_drag {name} member {member} Cd 1",
    ),
    # ------------------------------------------------ berths, lifts, floating shells
    _k(
        "shell",
        BEAMS,
        "Thin shell or plate",
        defines="shell",
        variant_at=2,
        variants={
            "plate": [
                Opt("size", "Length and width", "nums", 2, required=True, unit="m"),
                Opt("cells", "Cells along and across", "nums", 2, required=True),
            ],
            "cylinder": [
                Opt("radius", "Radius", unit="m", required=True),
                Opt("z", "From z to z", "nums", 2, required=True, unit="m"),
                Opt("cells", "Cells around and up", "nums", 2, required=True),
                Opt("bottom", "Closed below: rings", "int"),
            ],
            "mesh": [
                Opt("scale", "Scale"),
                Opt("rotz", "Turned about z", unit="deg"),
                Opt("at", "At", V3, unit="m"),
            ],
        },
        variant_positions={
            "plate": [
                Pos(3, "Corner x (m)", "num"),
                Pos(4, "Corner y (m)", "num"),
                Pos(5, "z (m)", "num"),
            ],
            "cylinder": [Pos(3, "Axis x (m)", "num"), Pos(4, "Axis y (m)", "num")],
            "mesh": [Pos(3, "Mesh file (.obj, .stl)", "file")],
        },
        opts=[
            Opt("E", "Young's modulus E", unit="Pa", required=True, instead=("Cm",)),
            Opt("nu", "Poisson's ratio", required=True, instead=("Cm",)),
            Opt("t", "Thickness", unit="m", required=True, instead=("Cm",)),
            Opt("rho", "Density", unit="kg/m³", required=True, instead=("mass",)),
            Opt("D", "Bending stiffness D", unit="N m", tip="With Cm and mass, instead of E"),
            Opt("Cm", "Membrane stiffness Cm", unit="N/m"),
            Opt("mass", "Mass per area", unit="kg/m²"),
            Opt("fabric", "A cloth", "flag"),
            Opt("pretension", "Pretension", unit="N/m"),
            Opt("beta", "Stiffness damping beta", unit="s"),
            Opt("attach", "Attached: body, within a box", "place", repeat=True),
            Opt("node", "A node to hold on to: name, point", "named", repeat=True),
        ],
        template="shell {name} plate 0 0 0 size 10 5 cells 20 10 E 1e9 nu 0.3 t 0.05 rho 500",
    ),
    _k(
        "fluid_sheet",
        HYDRO,
        "Shells floating on REEF3D::FNPF's water",
        defines="load",
        opts=[
            Opt("shell", "Shells", "shells", required=True),
            Opt("offset", "Underside below the nodes", unit="m"),
            Opt("tol", "Tolerance"),
            Opt("passes", "Passes at most", "int"),
        ],
        template="fluid_sheet {name} shell {shell}",
        single=True,
    ),
    _k(
        "hawser",
        HYDRO,
        "Mooring line of a berthed ship",
        defines="load",
        opts=[
            Opt("a", "Chock: body", "end", required=True),
            Opt("b", "Bollard: body", "end", required=True),
            Opt("EA", "EA", unit="N", required=True, instead=("curve",)),
            Opt("curve", "Load-elongation curve", "file", tip="Instead of EA"),
            Opt("relative", "The curve per MBL", "flag"),
            Opt("MBL", "Breaking load MBL", unit="N"),
            Opt("no_break", "Does not part", "flag"),
            Opt("tail", "Tail: length", unit="m"),
            Opt("tail_EA", "Tail: EA", unit="N"),
            Opt("inboard", "From the drum to the chock", unit="m"),
            Opt("pretension", "Pretension", unit="N"),
            Opt("L0", "Unstretched length", unit="m"),
            Opt("c", "Damping", unit="N s/m"),
            Opt("brake", "The brake slips at", unit="N"),
            Opt("constant_tension", "Constant-tension winch", unit="N"),
        ],
        template="hawser {name} a {body} 0 0 2 b ground 30 10 2 EA 1e7 pretension 1e5",
    ),
    _k(
        "fender",
        HYDRO,
        "Fender between a quay and a ship",
        defines="load",
        opts=[
            Opt("at", "At", V3, unit="m", required=True),
            Opt("direction", "Towards the ship", V3, required=True),
            Opt("height", "Height", unit="m", required=True),
            Opt("ship", "Ship", "body", required=True),
            Opt("on", "On the body (not the quay)", "body"),
            Opt("side", "A point of the ship's side", V3, unit="m"),
            Opt("cone", "Cone fender: rated reaction", unit="N"),
            Opt("curve", "Curve of deflection and reaction", "file"),
            Opt("linear", "Linear stiffness", unit="N/m"),
            Opt("rated_deflection", "Rated deflection", unit="m"),
            Opt("loss", "Loss on the way back"),
            Opt("friction", "Friction"),
        ],
        template="fender {name} at 0 0 2 direction 0 1 0 height 1 ship {body} linear 1e6",
    ),
    _k(
        "contact",
        BODIES,
        "Contact of a point with a surface",
        defines="load",
        opts=[
            Opt("a", "Point: body", "end", required=True),
            Opt("b", "Surface of the body", "body", required=True),
            Opt("plane", "Plane through", V3, unit="m", required=True, instead=("cone",)),
            Opt("normal", "Its normal, towards a", V3),
            Opt("cone", "Receptor: seat's centre", V3, unit="m"),
            Opt("radius", "Radius or free height", unit="m"),
            Opt("k", "Stiffness", unit="N/m", required=True, instead=("curve", "seat_radius")),
            Opt("curve", "Curve of compression and reaction", "file"),
            Opt("chi", "Damping chi", unit="s/m"),
            Opt("mu", "Friction"),
        ],
        template="contact {name} a {body} 0 0 0 b ground plane 0 0 -1 normal 0 0 1 k 1e6",
    ),
    _k(
        "winch",
        BODIES,
        "Winch or crane wire",
        defines="load",
        opts=[
            Opt("a", "Winch or crane tip: body", "end", required=True),
            Opt("b", "Hook: body", "end", required=True),
            Opt("EA", "EA", unit="N", required=True),
            Opt("k_a", "Stiffness of the crane", unit="N/m"),
            Opt("c", "Damping", unit="N s/m"),
            Opt("L0", "Wire out at the start", unit="m"),
            Opt("T0", "Tension at the start", unit="N"),
            Opt("hoist", "Hoists at", "word", unit="m/s", tip="Speed, > 0 up", repeat=True),
            Opt("tension", "Constant tension", unit="N"),
            Opt("compensate", "Heave compensation (0 - 1)"),
            Opt("to", "Compensated to: body, point", "place"),
            Opt("wire_mass", "Mass of the wire", unit="kg/m"),
            Opt("v_max", "Fastest", unit="m/s"),
            Opt("break_tension", "Breaks at", unit="N"),
        ],
        template="winch {name} a ground 0 0 20 b {body} 0 0 0 EA 1e7 T0 1e4",
    ),
    _k(
        "lifted",
        HYDRO,
        "Object lifted through the water surface",
        defines="load",
        opts=[
            Opt("body", "Body", "body", required=True),
            Opt("at", "Centre of its bottom", V3, unit="m", required=True),
            Opt(
                "box",
                "Box: length, width, height",
                V3,
                unit="m",
                required=True,
                instead=("cylinder",),
            ),
            Opt("cylinder", "Cylinder: diameter", unit="m"),
            Opt("height", "Its height", unit="m"),
            Opt("volume", "Volume of its material", unit="m³"),
            Opt("perforation", "Open share of its plan area"),
            Opt("Cs", "Slamming coefficient Cs"),
        ],
        template="lifted {name} body {body} at 0 0 0 box 4 4 2",
    ),
    _k(
        "transfer",
        BODIES,
        "Mass moved between bodies (cargo, ballast)",
        defines="load",
        opts=[
            Opt("from", "From: body, point", "place", required=True),
            Opt("to", "To: body, point", "place", required=True),
            Opt("mass", "Mass", unit="kg", required=True, instead=("file",)),
            Opt("start", "From", unit="s"),
            Opt("duration", "During", unit="s"),
            Opt("file", "Table of time and mass", "file"),
        ],
        template="transfer {name} from ground to {body} 0 0 0 mass 1000 start 10 duration 60",
    ),
    _k(
        "skirt_loss",
        HYDRO,
        "Losses at the skirts of a pontoon",
        defines="load",
        opts=[
            Opt("body", "Body", "body", required=True),
            Opt("p1", "From", V3, unit="m", required=True),
            Opt("p2", "To", V3, unit="m", required=True),
            Opt("breadth", "Breadth", unit="m", required=True),
            Opt("Cd", "Drag coefficient Cd", required=True, instead=("Q",)),
            Opt("skirts", "Depth of the skirts", unit="m"),
            Opt("Q", "Losses Q3 and Q5", "nums", 2, tip="Instead of Cd"),
            Opt("strips", "Strips", "int"),
            Opt("reaction", "Reaction on the water (FNPF)", "flag"),
        ],
        template="skirt_loss {name} body {body} p1 -10 0 0 p2 10 0 0 breadth 3 Cd 0.96 skirts 0.5",
    ),
    _k(
        "line_contact",
        HYDRO,
        "Dynamic lines that touch each other",
        defines="load",
        opts=[
            Opt("lines", "Lines", "words", required=True),
            Opt("against", "Against the lines", "words"),
            Opt("k", "Stiffness", unit="N/m"),
            Opt("c", "Damping", unit="N s/m"),
            Opt("mu", "Friction"),
            Opt("no_contact", "The wake alone", "flag"),
        ],
        template="line_contact {name} lines *",
    ),
    _k(
        "modal_damping",
        BEAMS,
        "Damping of a tower mode by mode",
        defines="load",
        opts=[
            Opt("members", "Members", "members", required=True),
            Opt("zeta", "Damping ratios", "nums", required=True),
            Opt("tip_mass", "Mass on top", unit="kg"),
            Opt("beta", "Stiffness damping above", unit="s"),
        ],
        template="modal_damping {name} members {member} zeta 0.01",
    ),
    _k(
        "cable_fatigue",
        HYDRO,
        "Fatigue of a dynamic line",
        positions=[Pos(1, "Line", "line"), Pos(2, "Component")],
        opts=[
            Opt("kT", "Stress per tension kT", unit="Pa/N", required=True),
            Opt("kC", "Stress per curvature kC", unit="Pa m", required=True),
            Opt("kM", "Stress per moment kM", unit="Pa/(N m)"),
            Opt("log_a", "S-N curve: log a", required=True),
            Opt("m", "S-N curve: m", required=True),
            Opt("m2", "S-N curve: m2"),
            Opt("N_knee", "S-N curve: cycles at the knee"),
            Opt("points", "Points around the section", "int"),
        ],
        template="cable_fatigue * conductor kT 200 kC 1.5e8 log_a 19.785 m 6.238",
    ),
    _k(
        "cable_fatigue_output",
        RUN,
        "Table of the lines' fatigue",
        opts=[
            Opt("file", "File", "word", tip="Default cable_fatigue.dat"),
            Opt("from", "From", unit="s"),
            Opt("every", "Written every", unit="s"),
        ],
        template="cable_fatigue_output from 100",
        single=True,
    ),
]

KEYWORDS: dict[str, Keyword] = {k.name: k for k in _LIST}

#: what an object of each kind is, for the user
OBJECTS = {
    "body": "body",
    "joint": "joint",
    "section": "section",
    "member": "member",
    "line_type": "line type",
    "soil": "soil",
    "rotor": "rotor",
    "modal": "modal coordinates",
    "point": "mooring point",
    "superelement": "superelement",
    "load": "load",
    "shell": "shell",
    "line": "mooring line",
    "sensor": "sensor",
    "controller": "controller",
    "study": "study",
}


def by_category() -> dict[str, list[Keyword]]:
    found: dict[str, list[Keyword]] = {c: [] for c in CATEGORIES}
    for k in _LIST:
        found[k.category].append(k)
    return found
