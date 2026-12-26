# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""How good the waves of a numerical wave tank are: spectra, reflection, spurious
waves, from a case folder (NumPy only, no drawing; figures and the batch command:
:mod:`lagoonviz.render.post`)::

    result = analyse("~/runs/flume")                  # everything worked out
    result.reflection["Kr"], result.spurious["free_2nd"], result.notes
    result = analyse("~/runs/flume", Recipe(start=40, end=80, gauges=["P1", "P2", "P3"]))

From ``ctrl.txt`` come the waves generated (B 92, B 93 or B 91), the water depth and
the test section (between the generation zone and the beach); from the wave gauges
(P 51) or, with fewer than three of them there, the free surface lines (P 52) the
surface elevation. The time window starts when the waves have passed the last gauge.

**The gauges.** Of those in the test section, the ones that see the same waves are
used: in front of the first body, structure or slope (:mod:`lagoonviz.core.tank` reads
them from the input files), and when an incident and a reflected wave still do not
explain what they show, the largest group of neighbours where they do. Gauges in a body
or on dry land are left out.

**Regular waves.** The elevation of every gauge is fitted with the harmonics of the
wave period, and every harmonic's complex amplitudes along the tank with waves of
known wavenumber:

- first harmonic: the incident and the reflected wave, exp(±ikx); their ratio is Kr.
  On a current (B 510, B 60; a ship's frame) the two have different wavelengths, and
  the current is fitted. Over a wave length or more, the loss of wave height along the
  tank (numerical damping, friction) is fitted too: ``decay``, per wave length;
- second and third harmonic (n): the *bound* wave that belongs to the nonlinear wave
  and travels with it, wavenumber n k, and *free* waves of the same frequency with
  the wavenumber K of the dispersion relation, forward and back. A free harmonic
  running with the waves is spurious: the wave generation made it (a wave theory of
  too low an order, a wavemaker's signal). It makes the wave's shape change along the
  tank with the beat length 2π / (K - n k).

Kr comes with its spread: what leaving out a gauge, or the first or second half of the
time window, changes.

**Irregular waves.** The spectra; incident and reflected spectra by least squares per
frequency (Mansard and Funke 1980 with three gauges); and the *long waves* below half
the peak frequency: the bound long wave of the wave groups (wavenumber ω / c_g), and
free long waves forward and back. Free long waves forward are spurious; the bound ones
are compared with second-order theory (:func:`bound_long_wave`). Free waves *above* the
peak are not judged: they cannot be told from the spectrum's own tail.

What cannot be separated with the gauges there is said, not guessed (``notes``): no
number is given when the waves fitted leave more than a tenth of the gauges' amplitudes
unexplained, or when more comes back than goes in.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from lagoonviz.core.analysis import spectrum, wave_parameters
from lagoonviz.core.campaign_results import IRREGULAR, REGULAR
from lagoonviz.core.tank import Tank, read_tank
from lagoonviz.core.waves import MOST_PHASE, G, reflection, wavenumber, zero_crossing

#: the folder in a case that the post-processing writes into
POST_FOLDER = "LAGOON_Post"
RESULT_FILE = "nwt.json"
#: B 92: a single wave or wave group, not a wave train
SINGLE = {9: "a solitary wave", 10: "a solitary wave"}
SINGLE |= dict.fromkeys((41, 42, 43), "a focused wave group")
#: a fit whose columns are nearer to each other than this cannot tell them apart
#: (condition number of the normalised columns)
CONDITION = 12.0
#: what the waves fitted leave over, of the amplitudes: above it the gauges do not
#: see the same waves (a structure or breaking between them, another depth), and no
#: number is given
MISFIT = 0.1
#: the same for the spectra of an irregular sea (per frequency, over Welch segments)
MISFIT_SEA = 0.25
#: more than this coming back is not a reflection
MOST_KR = 1.05
#: a Kr that changes more than this with a gauge or half of the window says nothing
MOST_SPREAD = 0.3
#: waves at a larger angle with the tank are not separated [deg]
OBLIQUE = 5.0
#: the views of the pictures
VIEWS = ("auto", "perspective", "top", "front", "right", "2d", "2d-front", "2d-right")
#: most pictures of a case
MOST_PICTURES = 200
#: most columns of a free surface line taken as gauges
LINE_POINTS = 41


# ======================================================================== what to do
@dataclass
class Recipe:
    """What the post-processing makes, and with what; 0, "" or empty: worked out."""

    spectra: bool = True
    reflection: bool = True
    spurious: bool = True
    #: pictures of the 3D view: times [s], "end", or "from:to:step"
    times: list = field(default_factory=lambda: ["end"])
    #: time window [s]
    start: float | None = None
    end: float | None = None
    #: the gauges used for reflection and spurious waves, by name ("P1", ...)
    gauges: list[str] = field(default_factory=list)
    depth: float = 0.0
    #: "auto" (B 92), "regular" or "irregular"
    waves: str = "auto"
    period: float = 0.0
    height: float = 0.0
    # ---- the pictures
    view: str = "auto"
    size: str = "1600x900"
    style: str = "studio"
    #: a saved session whose look (items, colours, camera) every case is shown with
    session: str = ""
    #: format of the figures
    figures: str = "png"
    # ---- discharge and flooded land (:mod:`lagoonviz.core.flood`)
    #: the discharge through lines and the balance of areas
    lines: bool = True
    #: the same ones for every run, {name, kind, points, turned}; empty: each run's own
    flows: list[dict] = field(default_factory=list)
    #: the water balance of the whole domain as well
    balance: bool = False
    #: the land that was flooded: "auto" (runs without waves), "yes" or "no"
    flood: str = "auto"
    #: maps for GIS of the whole run, their coordinate system ("": the case's), a pixel
    #: [m] (0: the grid's), and the depths [m] the area under water is divided at
    gis: bool = False
    crs: str = ""
    cell: float = 0.0
    depths: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Recipe:
        """From a JSON file (a file of an older or newer LAGOON: what it knows)."""
        if not isinstance(data, dict):
            raise ValueError("a recipe is a JSON object: {...}")
        known = {f.name for f in fields(cls)}
        recipe = cls(**{k: v for k, v in data.items() if k in known and v is not None})
        for name in ("times", "gauges", "flows", "depths"):  # ("P1,P2" or one value)
            value = getattr(recipe, name)
            if isinstance(value, str):
                value = [v.strip() for v in value.split(",") if v.strip()]
            setattr(recipe, name, value if isinstance(value, list) else [value])
        return recipe

    def check(self) -> Recipe:
        """Raises ``ValueError`` saying what cannot be; returns itself."""
        for name in ("start", "end", "depth", "period", "height", "cell"):
            value = getattr(self, name)
            if value is None and name in ("start", "end"):
                continue
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{name}: {value!r} is not a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name}: {value:g} is not possible")
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError(f"the time window ends ({self.end:g} s) before it starts")
        for name, values in (
            ("waves", ("auto", "regular", "irregular")),
            ("view", VIEWS),
            ("figures", ("png", "pdf", "svg")),
        ):
            if getattr(self, name) not in values:
                raise ValueError(f"{name}: {getattr(self, name)} (one of {', '.join(values)})")
        width, height = self.pixels
        if not (64 <= width <= 8192 and 64 <= height <= 8192):
            raise ValueError(f"size {self.size}: from 64 to 8192 pixels each way")
        picture_times(self.times, 1.0)
        self._check_flood()
        return self

    def _check_flood(self) -> None:
        from lagoon_format.geo import epsg_code

        from lagoonviz.core.flood import FLOOD, as_recipe
        from lagoonviz.core.geo.crs import is_known

        if self.flood not in FLOOD:
            raise ValueError(f"flood: {self.flood} (one of {', '.join(FLOOD)})")
        names = [as_recipe(line).name for line in self.flows]
        twice = {n for n in names if names.count(n) > 1}
        if twice:
            raise ValueError(f"two lines are called {', '.join(sorted(twice))}")
        try:
            self.depths = sorted(float(d) for d in self.depths)
        except (TypeError, ValueError):
            raise ValueError(f"depths: {self.depths} are not numbers") from None
        if any(not math.isfinite(d) or d <= 0 for d in self.depths):
            raise ValueError("depths: above 0")
        if self.crs and epsg_code(self.crs) is None and not is_known(self.crs):
            raise ValueError(f"{self.crs} is no coordinate system: one is written EPSG:25832")

    @property
    def pixels(self) -> tuple[int, int]:
        width, _, height = str(self.size).lower().partition("x")
        try:
            return int(width), int(height)
        except ValueError:
            raise ValueError(f"size {self.size}: like 1600x900") from None


def picture_times(times, last: float, first: float = 0.0) -> tuple[list[float], list[float]]:
    """(the times to show, those after the last output) of a recipe's ``times``:
    seconds, ``"end"`` or ``"from:to:step"`` (``to`` may be ``end``)."""
    wanted: list[float] = []

    def moment(text, whole) -> float:
        if str(text).strip().lower() == "end":
            return last
        try:
            value = float(text)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{whole}: a time in seconds, end, or from:to:step")
        return value

    for entry in times:
        parts = str(entry).split(":")
        if len(parts) == 1:
            wanted.append(moment(parts[0], entry))
            continue
        if len(parts) != 3:
            raise ValueError(f"{entry}: a time in seconds, end, or from:to:step")
        start, end, step = (moment(p, entry) for p in parts)
        if step <= 0:
            raise ValueError(f"{entry}: the step must be above 0")
        count = int(math.floor((min(end, last) - start) / step + 1e-9)) + 1
        if count > MOST_PICTURES:
            raise ValueError(f"{entry}: {count} pictures ({MOST_PICTURES} at most)")
        wanted += [start + i * step for i in range(max(count, 0))]
        if end > last * (1 + 1e-6) and parts[1].strip().lower() != "end":
            wanted.append(end)
    wanted = sorted(set(wanted))
    slack = 1e-6 * max(abs(last), 1.0)
    late = [t for t in wanted if t > last + slack]
    return sorted({max(t, first) for t in wanted if t <= last + slack}), late


@dataclass
class Waves:
    """The waves a case generates (ctrl.txt)."""

    regular: bool
    height: float  # H, or Hs
    period: float  # T, or Tp
    theory: int = 0  # B 92
    exact: bool = True  # the period is given (B 93), not from a wavelength (B 91)
    seen: bool = False  # the period is the gauges' (ctrl.txt does not say it)

    @property
    def frequency(self) -> float:
        return 1.0 / self.period

    def describe(self) -> str:
        if self.regular:
            return f"regular, H {self.height:g} m, T {self.period:.4g} s"
        return f"irregular, Hs {self.height:g} m, Tp {self.period:.4g} s"


@dataclass
class Gauge:
    name: str
    x: float
    y: float
    time: np.ndarray
    eta: np.ndarray


@dataclass
class Result:
    """What :func:`analyse` found; ``data`` holds the curves for the figures."""

    case: str
    name: str
    solver: str = ""
    waves: str = ""
    regular: bool = True
    height: float = float("nan")
    period: float = float("nan")
    depth: float = float("nan")
    window: tuple[float, float] = (float("nan"), float("nan"))
    source: str = ""
    #: a row per gauge: name, x, y, Hm0, Tp, Tm01, Tm02, H13, Hmax, Tmean, n
    gauges: list[dict] = field(default_factory=list)
    reflection: dict = field(default_factory=dict)
    spurious: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    #: discharge lines and balanced areas, and the flooded land (core.flood)
    flows: list[dict] = field(default_factory=list)
    flood: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "data"}
        return _plain(out)

    @classmethod
    def from_dict(cls, data: dict) -> Result:
        known = {f.name for f in fields(cls)} - {"data"}
        values = {k: v for k, v in data.items() if k in known}
        for key in ("height", "period", "depth"):
            values[key] = float("nan") if values.get(key) is None else values[key]
        values["window"] = tuple(
            float("nan") if v is None else v for v in values.get("window") or (None, None)
        )
        return cls(**values)

    def row(self) -> dict[str, object]:
        """The numbers of a case in a table of several (:data:`COLUMNS`)."""
        h = self.reflection.get("H_incident")
        return {
            "case": self.name,
            "waves": self.waves,
            "H target [m]": self.height,
            "H incident [m]": h,
            "H incident / target": h / self.height if h and self.height > 0 else None,
            "Kr": self.reflection.get("Kr"),
            "Kr +/-": self.reflection.get("Kr_spread"),
            "height lost per wave length": self.reflection.get("decay"),
            "free 2nd harmonic / H": self.spurious.get("free_2nd"),
            "free long waves / Hs": self.spurious.get("free_long"),
            "notes": "; ".join(self.notes),
        }


#: the columns of the table over cases
COLUMNS = (
    "case",
    "waves",
    "H target [m]",
    "H incident [m]",
    "H incident / target",
    "Kr",
    "Kr +/-",
    "height lost per wave length",
    "free 2nd harmonic / H",
    "free long waves / Hs",
    "notes",
)


def _plain(value):
    """For JSON: numbers as they are, NaN as null."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ======================================================================== the case
def _setup(folder: Path):
    from lagoonviz.core.data.setup import read_setup

    return read_setup(folder)


def generated_waves(setup, depth: float, recipe: Recipe | None = None) -> Waves | None:
    """The waves of ctrl.txt (B 92 with B 93, or B 91 and the depth), or as the
    recipe says; None without waves (B 90 0) or for a single wave. A sea from a file or
    from another model has no period here: 0, and it is ``seen`` in the gauges."""
    recipe = recipe or Recipe()
    ctrl = setup.ctrl
    kind = ctrl.int("B 92", 0)
    asked = recipe.waves != "auto" or recipe.period > 0
    if not asked and (ctrl.int("B 90", 0) == 0 or kind == 0 or kind in SINGLE):
        return None
    regular = kind in REGULAR if recipe.waves == "auto" else recipe.waves == "regular"
    if recipe.waves == "auto" and recipe.period > 0 and kind not in IRREGULAR:
        regular = True
    height, period, exact = 0.0, 0.0, True
    given, given_l = ctrl.values("B 93"), ctrl.values("B 91")
    if given and len(given) >= 2 and min(given[:2]) > 0:
        height, period = given[:2]
    elif given_l and len(given_l) >= 2 and min(given_l[:2]) > 0 and depth > 0:
        height, length = given_l[:2]
        k = 2.0 * math.pi / length
        period, exact = 2.0 * math.pi / math.sqrt(G * k * math.tanh(k * depth)), False
    if recipe.height > 0:
        height = recipe.height
    if recipe.period > 0:
        period, exact = recipe.period, True
    if period <= 0:
        return None if regular else Waves(False, height, 0.0, kind, False, seen=True)
    return Waves(regular, height, period, kind, exact)


def _no_waves(setup) -> str:
    """Why there is nothing to analyse, in words."""
    ctrl = setup.ctrl
    kind = ctrl.int("B 92", 0)
    if ctrl.int("B 90", 0) == 0:
        return "no waves in this run: they are switched off (B 90 is not 1)"
    if kind in SINGLE:
        return f"{SINGLE[kind]} (B 92 {kind}): reflection and spectra need a wave train"
    if kind == 0:
        return "no waves in ctrl.txt (B 92): give their period"
    return "no wave height and period in ctrl.txt (B 93 or B 91): give the period"


def _in_order(time: np.ndarray) -> np.ndarray:
    """Which values of a series to keep so that its time only grows: a run restarted
    from an earlier state writes that part again, and the later one counts. A last line
    cut in the middle of its number does not take the rest with it."""
    index = np.flatnonzero(np.isfinite(time))
    if index.size > 1 and time[index[-1]] <= time[index[-2]]:
        index = index[:-1]
    values = time[index]
    later = np.minimum.accumulate(np.append(values[1:], np.inf)[::-1])[::-1]
    out = np.zeros(time.size, bool)
    out[index[values < later]] = True
    return out


def _gauge_file(folder: Path, solver: str = ""):
    """The wave gauges' file of a run (P 51): the solver's of ctrl.txt when several
    wrote, the newest; else gauges placed on its surface afterwards; None without any."""
    from lagoonviz.core.data.series import PLACED, find_series
    from lagoonviz.core.sampling import recipe_of

    every = list(find_series(folder).values())
    files = [
        f for f in every if f.group == "wave gauges" and f.path.stem.lower().endswith("wsf-hg")
    ]
    if not files:
        placed = [(f, recipe_of(f.path)) for f in every if f.group == PLACED]
        files = [f for f, r in placed if r is not None and r.kind == "gauges" and not r.in_volume]
    own = [f for f in files if f.solver == solver]
    return max(own or files, key=lambda f: f.written() or 0.0) if files else None


def read_gauges(folder: Path, solver: str = "") -> list[Gauge]:
    """The wave gauges of a run (P 51), their times in order."""
    chosen = _gauge_file(folder, solver)
    if chosen is None:
        return []
    try:
        table = chosen.read_own()
    except (OSError, ValueError, IndexError):  # (nothing but its head yet)
        return []
    order = _in_order(np.asarray(table.time, float))
    out = []
    for name in table.names:
        where = table.locations.get(name)
        if where is None:
            continue
        eta = np.asarray(table.columns[name], float)
        ok = order & np.isfinite(eta) & (np.abs(eta) < 1e10)
        if ok.sum() > 8:
            out.append(Gauge(name, float(where[0]), float(where[1]), table.time[ok], eta[ok]))
    return out


def read_line_gauges(folder: Path, solver: str, section, points: int = LINE_POINTS) -> list[Gauge]:
    """The free surface line along x (P 52) as gauges: ``points`` places in the
    ``section``, at the line's print-out times."""
    from lagoonviz.core.data.profiles import find_profiles

    sets = [p for p in find_profiles(folder).values() if p.axis == "x" and not p.averaged]
    own = [p for p in sets if p.solver == solver]
    if not sets:
        return []
    lines = max(own or sets, key=lambda p: len(p.paths))
    if len(lines.paths) < 16:
        return []
    times, rows, xs, y = [], [], None, 0.0
    for time in lines.times:
        profile = lines.at(float(time))
        line = profile.lines.get(min(profile.lines)) if profile.lines else None
        if line is None or line.x.size < 4:
            continue
        if xs is None:
            low, high = section if section else (line.x[0], line.x[-1])
            xs, y = np.linspace(low, high, points), line.y
        order = np.argsort(line.x)
        rows.append(np.interp(xs, line.x[order], line.eta[order]))
        times.append(profile.time)
    if len(rows) < 16:
        return []
    time, eta = np.asarray(times), np.asarray(rows)
    return [Gauge(f"x{x:.4g}", float(x), y, time, eta[:, i]) for i, x in enumerate(xs)]


# ======================================================================== regular waves
def harmonics(time, eta, period: float, count: int = 4) -> tuple[np.ndarray, float]:
    """(mean and complex amplitudes A_0 .. A_n, rms of the rest) of a series by least
    squares: eta = A_0 + Re sum A_n exp(-i n omega t); any time steps."""
    time = np.asarray(time, float)
    eta = np.asarray(eta, float)
    omega = 2.0 * math.pi / period
    columns = [np.ones_like(time)]
    for n in range(1, count + 1):
        columns += [np.cos(n * omega * time), np.sin(n * omega * time)]
    matrix = np.stack(columns, axis=1)
    # weights: the time each value stands for (the steps vary), as an integral
    weight = np.sqrt(np.gradient(time) / max(float(np.mean(np.gradient(time))), 1e-300))
    found, *_ = np.linalg.lstsq(matrix * weight[:, None], eta * weight, rcond=None)
    rest = float(np.sqrt(np.mean(((matrix @ found - eta) * weight) ** 2)))
    amplitudes = np.empty(count + 1, complex)
    amplitudes[0] = found[0]
    amplitudes[1:] = found[1::2] + 1j * found[2::2]
    return amplitudes, rest


def separate(x, amplitudes, wavenumbers) -> tuple[np.ndarray, float, float]:
    """Complex amplitudes along x as the sum of waves exp(i k x) of the given (signed)
    wavenumbers: (each wave's amplitude at x[0], misfit, condition number). Misfit: the
    rms left over divided by the rms of the amplitudes. A wavenumber with an imaginary
    part belongs to a wave that loses height along x."""
    x = np.asarray(x, float) - float(np.min(x))
    values = np.asarray(amplitudes, complex)
    matrix = np.exp(1j * np.outer(x, np.asarray(wavenumbers, complex)))
    singular = np.linalg.svd(matrix, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if singular[-1] > 1e-12 else float("inf")
    if len(x) < len(wavenumbers):
        condition = float("inf")
    found, *_ = np.linalg.lstsq(matrix, values, rcond=None)
    size = float(np.sqrt(np.mean(np.abs(values) ** 2)))
    rest = float(np.sqrt(np.mean(np.abs(matrix @ found - values) ** 2)))
    return found, (rest / size if size > 0 else 0.0), condition


def stokes_wavenumber(period: float, depth: float, height: float) -> float:
    """k of a regular wave with the amplitude dispersion of 3rd-order Stokes waves;
    linear for long waves (Ursell number above 26)."""
    k = float(wavenumber(1.0 / period, depth)[0])
    if height <= 0 or height * (2 * math.pi / k) ** 2 / depth**3 > 26.0:
        return k
    omega = 2.0 * math.pi / period
    a = 0.5 * height
    for _ in range(50):
        kd = min(k * depth, 50.0)
        cosh2 = math.cosh(2.0 * kd)
        factor = 1.0 + (k * a) ** 2 * (5.0 + 2.0 * cosh2 + 2.0 * cosh2**2) / (
            8.0 * math.sinh(kd) ** 4
        )
        new = omega**2 / (G * math.tanh(kd) * factor)
        if abs(new - k) < 1e-10 * k:
            break
        k = 0.5 * (k + new)
    return k


def doppler_wavenumber(omega: float, depth: float, current: float = 0.0) -> float:
    """The wavenumber of a wave of the (seen) angular frequency ``omega`` running along
    a ``current`` (negative: against it): (ω - U k)² = g k tanh(k h). NaN when the
    current stops it."""
    k = float(wavenumber(omega / (2.0 * math.pi), depth)[0])
    if current == 0.0:
        return k
    k *= 1e-3  # (from the left, Newton's steps never go past the first root)
    for _ in range(200):
        tanh = math.tanh(min(k * depth, 50.0))
        own = math.sqrt(G * k * tanh)
        slope = current + 0.5 * G * (tanh + k * depth * (1.0 - tanh**2)) / own
        if slope <= 0:
            return float("nan")
        step = (omega - current * k - own) / slope
        k += step
        if abs(step) < 1e-12 * k:
            return k
    return float("nan")


@dataclass
class Train:
    """An incident and a reflected wave through the gauges' first harmonic."""

    incident: complex  # at the first gauge
    reflected: complex
    forward: complex  # their wavenumbers; the imaginary part: the height they lose
    back: complex
    misfit: float
    condition: float
    current: float = 0.0
    fitted: bool = False  # the wavenumber is the gauges', not only theory's

    @property
    def kr(self) -> float:
        a_i = abs(self.incident)
        return abs(self.reflected) / a_i if a_i > 0 else float("nan")

    @property
    def one_way(self) -> bool:
        """Nothing can come back: the current is faster than a wave against it."""
        return not math.isfinite(abs(self.back))

    @property
    def waves(self) -> list[tuple[complex, complex]]:
        """(amplitude, wavenumber) of the incident and, if there can be one, the
        reflected wave."""
        out = [(self.incident, self.forward)]
        return out if self.one_way else [*out, (self.reflected, -self.back)]

    @property
    def wavelength(self) -> float:
        return 2.0 * math.pi / self.forward.real


def _train(x, first, forward, back, current=0.0, fitted=False) -> Train:
    if not math.isfinite(abs(back)):
        found, misfit, condition = separate(x, first, (forward,))
        return Train(found[0], 0j, forward, back, misfit, condition, current, fitted)
    found, misfit, condition = separate(x, first, (forward, -back))
    return Train(found[0], found[1], forward, back, misfit, condition, current, fitted)


def _least(make, values) -> Train | None:
    """The train of least misfit of ``make(value)`` over the ``values`` (even steps),
    refined between them; None when it is at an end of them (nothing found)."""
    trains = [make(v) for v in values]
    misfits = np.array([t.misfit if t is not None else np.inf for t in trains])
    best = int(np.argmin(misfits))
    if best in (0, len(values) - 1) or not np.isfinite(misfits[best - 1 : best + 2]).all():
        return None
    a, b, c = misfits[best - 1 : best + 2] ** 2
    curve = a - 2 * b + c
    shift = 0.5 * (a - c) / curve if curve > 0 else 0.0
    finer = make(values[best] + shift * (values[1] - values[0]))
    return finer if finer is not None and finer.misfit <= misfits[best] else trains[best]


def fit_train(x, first, period: float, depth: float, current: float = 0.0, moving=False) -> Train:
    """The incident and the reflected wave that fit the gauges' first harmonic best:
    with the wavelength of theory (3rd-order Stokes) for two gauges or a short row; for
    three or more over half a wave length theirs (the amplitude dispersion and the grid
    shift it by some percent: over 700 real rows of three gauges one to three wave lengths
    long, the median error of Kr goes from 0.007 to 0.002), and for five or more over a
    whole one the height lost on the way. ``moving``:
    there is a current (or a ship's frame): when the one given does not explain the
    gauges, the one that does is looked for (four gauges or more)."""
    omega = 2.0 * math.pi / period
    x, first = np.asarray(x, float), np.asarray(first, complex)
    linear = float(wavenumber(1.0 / period, depth)[0])
    steep = stokes_wavenumber(period, depth, 2.0 * float(np.median(np.abs(first)))) / linear

    def on(u: float) -> Train | None:
        ahead, behind = doppler_wavenumber(omega, depth, u), doppler_wavenumber(omega, depth, -u)
        if not math.isfinite(ahead):
            return None
        return _train(x, first, steep * ahead, steep * behind, u, u != current)

    train = on(current) or _train(x, first, steep * linear, steep * linear)
    if len(x) < 3 or np.ptp(x) * train.forward.real < math.pi:
        return train
    speed = omega / linear
    ranges = [(current - 0.2 * speed, current + 0.2 * speed)]
    if current == 0.0 and len(x) > 4:
        ranges.append((-0.6 * speed, 1.5 * speed))
    for low, high in ranges if moving and len(x) > 3 else []:
        if train.misfit > 0.3 * MISFIT:
            better = _least(on, np.linspace(low, high, int(round((high - low) / speed * 200)) + 1))
            if better is not None and better.misfit < 0.5 * train.misfit:
                train = better

    def longer(scale: float) -> Train:
        return _train(
            x, first, scale * start.forward, scale * start.back, start.current, scale != 1.0
        )

    def losing(rate: float) -> Train:
        return _train(
            x, first, start.forward.real + 1j * rate, start.back.real + 1j * rate,
            start.current, start.fitted,
        )  # fmt: skip

    start = train
    reach = 0.06 if len(x) > 4 else 0.04
    train = _least(longer, np.linspace(1 - reach, 1 + reach, 121)) or train
    if len(x) > 4 and np.ptp(x) > train.wavelength:
        start = train
        rates = np.linspace(-0.05, 0.25, 121) / train.wavelength
        train = _least(losing, rates) or train
    return train


def _values_per_period(series, period: float) -> float:
    """The fewest values a gauge has per wave period (over the whole period)."""
    return min(t.size * period / max(float(t[-1] - t[0]), 1e-12) for t, _e in series)


def _harmonic_table(series, period: float, count: int) -> tuple[np.ndarray, np.ndarray]:
    """(gauges x harmonics complex amplitudes, rms of the rest per gauge)."""
    fits = [harmonics(t, e, period, count) for t, e in series]
    return np.array([f[0] for f in fits]), np.array([f[1] for f in fits])


def _seen_period(gauges: list[Gauge], start: float, end: float, period: float) -> float:
    """The period the gauges show, when it is not the ``period`` of ctrl.txt (a ship's
    frame, a wavemaker's own signal): the one whose harmonics explain them; else
    ``period``."""
    series = [(g.time[k], g.eta[k]) for g in gauges if (k := _inside(g, start, end)) is not None]
    series = series[:: max(len(series) // 5, 1)]
    if not series or _values_per_period(series, period) < 6 or end - start < 4 * period:
        return period
    size = np.array([float(np.std(e)) for _t, e in series])
    if not (size > 0).all():
        return period

    def rest(t: float) -> float:
        return float(np.median(_harmonic_table(series, t, 2)[1] / size))

    now = rest(period)
    if now < 0.4:
        return period
    # steps of a tenth of what the window tells apart
    step = 0.1 * period / max(end - start, period)
    tries = period * np.exp(np.arange(math.log(0.4), math.log(2.5), step))
    rests = np.array([rest(float(t)) for t in tries])
    best = int(np.argmin(rests))
    if rests[best] > 0.25 or rests[best] > 0.5 * now:
        return period
    # (twice the period explains the waves as well: the shortest that does)
    good = np.flatnonzero(rests <= rests[best] + 0.02)
    near = float(tries[good[0] + int(np.argmin(rests[good[0] : good[0] + 10]))])
    finer = near * np.exp(np.linspace(-step, step, 41))
    return float(finer[int(np.argmin([rest(float(t)) for t in finer]))])


def _found_period(gauges: list[Gauge], start: float, end: float, period: float) -> float:
    """The waves' period near ``period`` (known from a wavelength only, B 91): where
    the harmonics leave least."""
    tries = period * np.linspace(0.94, 1.06, 121)
    power = np.zeros(tries.size)
    for gauge in gauges[:5]:
        keep = _inside(gauge, start, end)
        if keep is None:
            continue
        for i, t in enumerate(tries):
            power[i] += harmonics(gauge.time[keep], gauge.eta[keep], t, 1)[1] ** 2
    return float(tries[int(np.argmin(power))]) if power.any() else period


def _neighbours(x, first, period: float, depth: float) -> list[int] | None:
    """The largest group of three or more neighbouring gauges, within three wave
    lengths, that see one incident and one reflected wave; of equal ones the first the
    waves meet. None: there is none."""
    length = 2.0 * math.pi / float(wavenumber(1.0 / period, depth)[0])
    theory = stokes_wavenumber(period, depth, 2.0 * float(np.median(np.abs(first))))
    best: tuple[int, float] | None = None
    chosen = None
    for low in range(len(x) - 2):
        for high in range(low + 3, len(x) + 1):
            if high - low == len(x) or x[high - 1] - x[low] > 3.0 * length:
                continue
            if best is not None and high - low <= best[0]:
                continue
            if high - low == 3:  # (with their own wavelength three fit nearly always)
                train = _train(x[low:high], first[low:high], theory, theory)
            else:
                train = fit_train(x[low:high], first[low:high], period, depth)
            # (three of many fit by chance: they have only two numbers to spare)
            if high - low == 3 and len(x) > 6:
                continue
            limit = 0.5 * MISFIT if high - low == 3 else 0.8 * MISFIT
            if train.misfit <= limit and train.condition <= CONDITION and train.kr <= MOST_KR:
                best, chosen = (high - low, train.misfit), list(range(low, high))
    return chosen


def _spread(x, first, train: Train) -> float:
    """How much Kr changes when a gauge is left out (four or more), or the wavelength
    is half a percent another one (fewer)."""
    if len(x) > 3:
        tried = [
            _train(np.delete(x, i), np.delete(first, i), train.forward, train.back)
            for i in np.unique(np.linspace(0, len(x) - 1, min(len(x), 12)).round().astype(int))
        ]
    else:
        tried = [_train(x, first, c * train.forward, c * train.back) for c in (0.995, 1.005)]
    changes = [abs(t.kr - train.kr) for t in tried if t.condition <= 2 * CONDITION]
    return max(changes, default=float("nan"))


def _regular(result: Result, recipe: Recipe, waves: Waves, gauges, tank: Tank, depth) -> None:
    start, end = result.window
    period = waves.period
    gauges = [g for g in gauges if _inside(g, start, end) is not None]
    series = [(g.time[k], g.eta[k]) for g in gauges for k in [_inside(g, start, end)]]
    if not series:
        result.notes.append("no gauge has values in the time window")
        return
    per_period = _values_per_period(series, period)
    count = int(min(4, (per_period - 1) // 2.5))
    if count < 1:
        result.notes.append(f"{per_period:.1f} values per period: too few for the harmonics")
        return
    table, _rest = _harmonic_table(series, period, count)
    for row in result.gauges:
        for g, a in zip(gauges, table, strict=True):
            if row["name"] == g.name:
                row.update({f"a{n}": float(abs(a[n])) for n in range(1, count + 1)})
    if tank.oblique > OBLIQUE or tank.short_crested:
        result.notes.append(_sideways(tank))
        return
    if len(gauges) < 2:
        result.notes.append("one gauge in the test section: reflection needs two or more")
        return
    x = np.array([tank.direction * g.x for g in gauges])
    size = 2.0 * float(np.median(np.abs(table[:, 1])))
    if not size > 0.01 * waves.height:
        result.notes.append(f"nearly no waves at the gauges (about {size:.2g} m high)")
        return
    train = fit_train(x, table[:, 1], period, depth, tank.current, tank.moving)
    if train.misfit > MISFIT and not recipe.gauges:
        some = _neighbours(x, table[:, 1], period, depth) if not tank.moving else None
        if some is not None:
            gauges, table, x = [gauges[i] for i in some], table[some], x[some]
            series = [series[i] for i in some]
            train = fit_train(x, table[:, 1], period, depth)
            result.notes.append(
                f"used: {_names(gauges)}. All the gauges together do not show one incident and "
                "one reflected wave (a structure, breaking or another depth between them?)"
            )
            _mark_used(result, gauges)
    first = table[:, 1]
    result.data["harmonics"] = {
        "x": np.array([g.x for g in gauges]),
        "amplitudes": table,
        "k": train.forward.real,
        "fits": {1: _in_tank(train.waves, x, tank)},
    }
    if train.condition > CONDITION:
        result.notes.append(
            "reflection not separated: the gauges are about half a wave length "
            f"({train.wavelength / 2:.3g} m) apart, or too near each other"
        )
        return
    a_i, a_r = float(abs(train.incident)), float(abs(train.reflected))
    spread = _spread(x, first, train)
    halves = _halves(series, x, period, (start, end), train)
    doubt = max((v for v in (spread, _change(halves)) if math.isfinite(v)), default=0.0)
    withheld = train.misfit > MISFIT or train.kr > MOST_KR or doubt > MOST_SPREAD
    found: dict = {
        "method": f"first harmonic, {len(gauges)} gauges",
        "gauges": [g.name for g in gauges],
        "misfit": train.misfit,
    }
    if train.misfit > MISFIT:
        result.notes.append(
            f"no reflection given: one incident and one reflected wave leave {train.misfit:.0%} of "
            "the gauges' first harmonic unexplained: a structure, breaking or another depth "
            "between them? Choose the gauges in front of it"
        )
    elif train.kr > MOST_KR:
        result.notes.append(
            f"no reflection given: more waves come back ({2 * a_r:.3g} m) than go in "
            f"({2 * a_i:.3g} m): do they come from the other side, or is the tank still filling?"
        )
    elif withheld and halves and _change(halves) > spread:
        result.notes.append(
            f"no reflection given: the waves are not steady, Kr {halves[0]:.2f} in the first half "
            f"of the window and {halves[1]:.2f} in the second"
        )
    elif withheld:
        result.notes.append(
            f"no reflection given: it hangs on single gauges (Kr {train.kr:.2f} ± {spread:.2f})"
        )
    if tank.current or abs(train.current) > 0.03 * train.wavelength / period:
        found["current"] = tank.direction * train.current
        text = f"the gauges show waves on a current of {tank.direction * train.current:.3g} m/s"
        if tank.current and abs(train.current - tank.current) > 0.1 * abs(tank.current):
            text += f" (given: {tank.direction * tank.current:.3g} m/s)"
        result.notes.append(text)
    if train.one_way and not withheld:
        found.update(H_incident=2.0 * a_i, wavelength=train.wavelength)
        result.notes.append("nothing comes back against this current: it is faster than the waves")
    elif not withheld:
        found.update(
            Kr=train.kr,
            Kr_spread=doubt,
            H_incident=2.0 * a_i,
            H_reflected=2.0 * a_r,
            wavelength=train.wavelength,
        )
        if halves:
            found["Kr_halves"] = list(halves)
            if _change(halves) > max(0.02, 0.1 * train.kr):
                result.notes.append(
                    f"the waves have not settled: Kr {halves[0]:.2f} in the first half of the "
                    f"window, {halves[1]:.2f} in the second"
                )
        if len(x) > 4 and np.ptp(x) > train.wavelength and train.misfit < 0.5 * MISFIT:
            found["decay"] = 1.0 - math.exp(-train.forward.imag * train.wavelength)
    if recipe.reflection:
        result.reflection = found
    if recipe.spurious and not withheld:
        _spurious(result, waves, table, x, train, tank, depth)


def _change(halves) -> float:
    return abs(halves[1] - halves[0]) if halves else float("nan")


def _halves(series, x, period: float, window, train: Train) -> tuple[float, float] | None:
    """Kr of the first and of the second half of the window (whole periods, two or more
    in each)."""
    start, end = window
    half = int((end - start) / period + 1e-6) // 2 * period
    if half < 2 * period - 1e-9:
        return None
    out = []
    for low, high in ((start, start + half), (end - half, end)):
        first = []
        for t, e in series:
            keep = (t >= low - 1e-9) & (t <= high + 1e-9)
            if keep.sum() < 8:
                return None
            first.append(harmonics(t[keep], e[keep], period, 2)[0][1])
        out.append(_train(x, first, train.forward, train.back).kr)
    return out[0], out[1]


def _in_tank(waves, x, tank: Tank) -> list[tuple[complex, complex]]:
    """The waves fitted as (amplitude at the smallest x, wavenumber along +x) for the
    figures: the fit runs along the waves, which may run against x."""
    if tank.direction > 0:
        return list(waves)
    span = float(np.ptp(x))
    return [(a * np.exp(1j * k * span), -k) for a, k in waves]


def _metres(value: float) -> str:
    return f"{value:.3g} m" if value < 1000 else f"{value / 1000:.3g} km"


def _names(gauges: list[Gauge]) -> str:
    if len(gauges) <= 3:
        return ", ".join(g.name for g in gauges)
    x = sorted(g.x for g in gauges)
    return f"the {len(gauges)} gauges from x = {x[0]:.4g} to {x[-1]:.4g} m"


def _mark_used(result: Result, gauges: list[Gauge]) -> None:
    names = {g.name for g in gauges}
    for row in result.gauges:
        row["used"] = row["name"] in names


def _sideways(tank: Tank) -> str:
    if tank.short_crested:
        return "a sea with directional spreading (B 130): spectra only, no reflection"
    return f"waves at {tank.oblique:.3g}° to the tank (B 105): spectra only, no reflection"


def _spurious(result: Result, waves: Waves, table, x, train: Train, tank: Tank, depth) -> None:
    """The bound and the free waves of the second and third harmonic."""
    period, a_i = waves.period, float(abs(train.incident))
    omega = 2.0 * math.pi / period
    found: dict = {"method": f"harmonics at {len(x)} gauges", "harmonics": []}

    def free_waves(n: int) -> tuple[float, float]:
        return (
            doppler_wavenumber(n * omega, depth, train.current),
            doppler_wavenumber(n * omega, depth, -train.current),
        )

    for n in range(2, min(table.shape[1] - 1, 3) + 1):
        ahead, behind = free_waves(n)
        if not math.isfinite(ahead):
            continue
        waves_n = [n * train.forward, ahead]
        if math.isfinite(behind):
            waves_n.append(-behind)
        if len(x) > 4 and train.kr > 0.1 and len(waves_n) == 3:
            waves_n.append(-n * train.back)
        parts, rest, condition = separate(x, table[:, n], waves_n)
        apart = abs(ahead - n * train.forward.real)
        left = rest * float(np.sqrt(np.mean(np.abs(table[:, n]) ** 2))) / a_i
        entry = {
            "n": n,
            "beat_length": 2.0 * math.pi / apart if apart > 1e-9 else float("inf"),
            "separated": bool(condition <= CONDITION),
            "condition": condition,
        }
        if entry["separated"]:
            bound, forward, back = (float(abs(p)) for p in [*parts, 0.0][:3])
            entry.update(
                bound=bound / a_i, free=forward / a_i, free_reflected=back / a_i,
                misfit=rest, left=left,
            )  # fmt: skip
            result.data["harmonics"]["fits"][n] = _in_tank(
                list(zip(parts, waves_n, strict=True)), x, tank
            )
        found["harmonics"].append(entry)
    second = next((h for h in found["harmonics"] if h["n"] == 2), None)
    result.spurious = found
    if second is None:
        result.notes.append("too few values per period for the second harmonic")
    elif not second["separated"]:
        result.notes.append(
            "spurious waves not separated: the second harmonic's beat length is "
            f"{_metres(second['beat_length'])}, and three gauges or more spread over a good part "
            f"of it are needed; {_suggestion(result, waves, depth)}"
        )
    elif second["left"] > 0.02 and second["misfit"] > 0.4:
        result.notes.append(
            "no spurious waves given: a bound and free waves do not explain the second harmonic "
            f"({second['left']:.1%} of the wave is left)"
        )
    else:
        found["free_2nd"] = second["free"]
        found["bound_2nd"] = second["bound"]
        found["bound_2nd_theory"] = stokes_second(train.forward.real, depth, a_i) / a_i
        found["free_2nd_uncertainty"] = second["left"]
        if not train.fitted:  # what half a percent in k changes (few gauges, far apart: much)
            free = [k for k in (free_waves(2)[0], -free_waves(2)[1]) if math.isfinite(k)]
            tried = [
                float(abs(separate(x, table[:, 2], [2 * c * train.forward, *free])[0][1])) / a_i
                for c in (0.995, 1.005)
            ]
            spread = max(abs(v - second["free"]) for v in tried)
            found["free_2nd_uncertainty"] = max(spread, second["left"])
            if spread > 0.01:
                result.notes.append(
                    f"free second harmonic known to ±{spread:.1%} of the wave only: few gauges "
                    f"far apart; {_suggestion(result, waves, depth)}"
                )


def stokes_second(k: float, depth: float, a: float) -> float:
    """The amplitude of the bound second harmonic of a 2nd-order Stokes wave."""
    kd = min(k * depth, 50.0)
    return a * a * k * math.cosh(kd) * (2.0 + math.cosh(2.0 * kd)) / (4.0 * math.sinh(kd) ** 3)


def _inside(gauge: Gauge, start: float, end: float):
    keep = (gauge.time >= start - 1e-9) & (gauge.time <= end + 1e-9)
    return keep if keep.sum() >= 8 else None


# ======================================================================== irregular waves
def difference_coefficient(f1, f2, depth: float) -> np.ndarray:
    """Second-order theory's difference interaction of two long-crested waves going the
    same way (Sharma and Dean 1981): the bound long wave at f1 - f2 of amplitudes a1,
    a2 has the amplitude a1 a2 |D|, D returned [1/m]."""
    f1, f2 = np.broadcast_arrays(np.asarray(f1, float), np.asarray(f2, float))
    k1 = wavenumber(f1.ravel(), depth).reshape(f1.shape)
    k2 = wavenumber(f2.ravel(), depth).reshape(f2.shape)
    r1, r2 = (2 * np.pi * f1) ** 2 / G, (2 * np.pi * f2) ** 2 / G
    s1, s2 = np.sqrt(r1), np.sqrt(r2)
    k = np.abs(k1 - k2)
    bottom = (s1 - s2) ** 2 - k * np.tanh(k * depth)
    top = (s1 - s2) * (s2 * (k1**2 - r1**2) - s1 * (k2**2 - r2**2)) + 2 * (s1 - s2) ** 2 * (
        k1 * k2 + r1 * r2
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        d = top / bottom
        return 0.5 * ((d - (k1 * k2 + r1 * r2)) / (s1 * s2) + (r1 + r2))


def bound_long_wave(frequency, density, depth: float, low: float, high: float) -> np.ndarray:
    """The spectrum of the bound long waves of a (long-crested) sea by second-order
    theory: 2 ∫ D² S(f + Δf) S(f) df at the frequencies given, from the sea's
    spectrum between ``low`` and ``high`` Hz."""
    f = np.asarray(frequency, float)
    s = np.where((f >= low) & (f <= high), np.asarray(density, float), 0.0)
    step = float(f[1] - f[0])
    sea = np.flatnonzero(s > 1e-6 * max(float(s.max()), 1e-300))
    out = np.zeros(f.size)
    for shift in range(1, f.size):
        pairs = sea[sea + shift < f.size]
        pairs = pairs[s[pairs + shift] > 0]
        if pairs.size == 0:
            continue
        d = difference_coefficient(f[pairs + shift], f[pairs], depth)
        out[shift] = 2.0 * float(np.sum(d**2 * s[pairs + shift] * s[pairs])) * step
    return out


def pick_three(x: np.ndarray, peak: float, depth: float, most: float = math.inf) -> list[int]:
    """Three gauges whose spacing separates incident and reflected waves best between
    0.7 and 2 times the ``peak`` frequency, not further than ``most`` apart (a short
    record: :func:`farthest`); two when no three are; none when no two are."""
    from itertools import combinations

    k = wavenumber(np.linspace(0.7, 2.0, 27) * peak, depth)
    index = range(len(x))
    if len(x) > 30:
        index = np.unique(np.linspace(0, len(x) - 1, 30).round().astype(int))
    best, chosen = -1.0, []
    most = min(most, 2.0 * math.pi / k[0])
    for trio in combinations(index, 3):
        place = x[list(trio)]
        if np.ptp(place) > most:  # (within a wave length: far apart, the
            continue  # phases between them drift within a frequency bin)
        spacing = np.abs(place[:, None] - place[None, :])[np.triu_indices(3, 1)]
        # the determinant of the least squares problem, 1 at best
        score = float(np.min(np.sum(np.sin(np.outer(k, spacing)) ** 2, axis=1)))
        if score > best + 1e-9:
            best, chosen = score, [int(i) for i in trio]
    if chosen:
        return chosen
    for a, b in combinations(index, 2):
        score = float(np.min(np.sin(k * abs(x[b] - x[a])) ** 2))
        if abs(x[b] - x[a]) <= most and score > best + 1e-9:
            best, chosen = score, [int(a), int(b)]
    return chosen


def farthest(length: float, peak: float, depth: float) -> float:
    """How far apart gauges may be for spectra from pieces of the record ``length`` s
    long: the waves' phase between them must not drift within a frequency step
    (:data:`lagoonviz.core.waves.MOST_PHASE`)."""
    near = wavenumber(np.array([peak, peak + 2.0 / length]), depth)
    return 0.8 * MOST_PHASE / float(near[1] - near[0])


def _long_waves(gauges, x, start, end, depth, peak):
    """The long waves below half the peak frequency at the gauges as a bound wave
    (ω / c_g), a free wave forward and one back, per frequency over Welch segments:
    (frequency, densities of the three, separated)."""
    from lagoonviz.core.waves import _segments, _together

    even, values, dt = _together([g.time for g in gauges], [g.eta for g in gauges], start, end)
    x = x - x.min()
    # segments long enough for the long waves: 40 peak periods, at least one
    parts = max(int(2 * (end - start) * peak / 40.0) - 1, 1)
    length, starts = _segments(even.size, parts)
    window = np.hanning(length)
    scale = 2.0 / (np.sum(window**2) / dt) / len(starts)
    frequency = np.fft.rfftfreq(length, dt)
    band = np.flatnonzero((frequency > 1.5 / (length * dt)) & (frequency < 0.5 * peak))
    kp = float(wavenumber(peak, depth)[0])
    group = (
        0.5 * 2 * math.pi * peak / kp * (1 + 2 * kp * depth / math.sinh(min(2 * kp * depth, 700)))
    )
    free = wavenumber(frequency[band], depth)
    bound = 2.0 * math.pi * frequency[band] / group
    out = np.zeros((3, band.size))
    usable = np.zeros(band.size, bool)
    spectra = np.array(
        [
            [
                np.fft.rfft((v[s : s + length] - v[s : s + length].mean()) * window)[band]
                for v in values
            ]
            for s in starts
        ]
    )  # (segments, gauges, band)
    for j in range(band.size):
        # numpy's transform has e^{-i omega t}: a wave forward is e^{-ikx}
        waves = [-bound[j], -free[j], free[j]]
        condition = separate(x, np.ones(x.size), waves)[2]
        usable[j] = condition <= CONDITION
        inverse = np.linalg.pinv(np.exp(1j * np.outer(x, waves)))
        out[:, j] = scale * np.sum(np.abs(inverse @ spectra[:, :, j].T) ** 2, axis=1)
    return frequency[band], out, usable


def _hm0(frequency, density) -> float:
    if len(frequency) < 2:
        return float("nan")
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return 4.0 * math.sqrt(max(float(integrate(density, frequency)), 0.0))


def _seen_peak(gauges: list[Gauge]) -> float:
    """The peak period of a sea ctrl.txt gives none for: of the gauges' spectra over
    the second half of the run."""
    first, last = max(g.time[0] for g in gauges), min(g.time[-1] for g in gauges)
    total, frequency = None, None
    for gauge in gauges[:: max(len(gauges) // 5, 1)]:
        f, s = spectrum(gauge.time, gauge.eta, 4, 0.5 * (first + last), last)
        even = np.interp(frequency, f, s) if frequency is not None else s
        frequency = f if frequency is None else frequency
        total = even if total is None else total + even
    k = int(np.argmax(total[1:])) + 1
    return 1.0 / float(frequency[k])


def _irregular(result: Result, recipe: Recipe, waves: Waves, gauges, tank: Tank, depth) -> None:
    start, end = result.window
    peak = waves.frequency
    if tank.oblique > OBLIQUE or tank.short_crested:
        result.notes.append(_sideways(tank))
        return
    if tank.moving and tank.current:
        result.notes.append("an irregular sea on a current (B 510): spectra only, no reflection")
        return
    if len(gauges) < 2:
        result.notes.append("one gauge in the test section: reflection needs two or more")
        return
    x = np.array([tank.direction * g.x for g in gauges])
    parts = int(np.clip(2 * (end - start) * peak / 20.0 - 1, 1, 64))
    most = farthest(2.0 * (end - start) / (parts + 1), peak, depth)
    chosen = [gauges[i] for i in pick_three(x, peak, depth, most)]
    if len(chosen) < 2:
        result.notes.append(
            f"no reflection given: the gauges are more than {most:.3g} m apart, too far for the "
            f"spectra of this sea; {_suggestion(result, waves, depth)}"
        )
        return
    x_used = [tank.direction * g.x for g in chosen]

    def between(low: float, high: float):
        return reflection(
            [g.time for g in chosen],
            [g.eta for g in chosen],
            x_used,
            depth,
            low,
            high,
            int(np.clip(2 * (high - low) * peak / 20.0 - 1, 1, 64)),
            band=(0.5 * peak, 3.0 * peak),
        )

    try:
        found = between(start, end)
    except ValueError as error:
        result.notes.append(f"no reflection given: {error}")
        return
    result.data["reflection"] = found
    f, sea = found.frequency, found.incident
    covered = found.valid[(f > 0.8 * peak) & (f < 1.5 * peak)]
    if covered.size and covered.mean() < 0.7:
        result.notes.append(
            "reflection: the gauges' spacing is near half a wave length for part of the "
            f"spectrum; {_suggestion(result, waves, depth)}"
        )
    numbers = {"method": found.method, "gauges": [g.name for g in chosen]}
    if len(chosen) > 2:
        numbers["misfit"] = found.misfit
    withheld = True
    if not math.isfinite(found.kr):
        result.notes.append("no reflection given: the waves do not separate at these gauges")
    elif found.misfit > MISFIT_SEA:
        result.notes.append(
            f"no reflection given: incident and reflected waves leave {found.misfit:.0%} of the "
            "gauges' spectra unexplained: a structure, breaking or another depth between them?"
        )
    elif found.kr > MOST_KR:
        result.notes.append(
            f"no reflection given: more waves come back ({found.hm0_reflected:.3g} m) than go in "
            f"({found.hm0_incident:.3g} m): do they come from the other side?"
        )
    else:
        withheld = False
        numbers.update(Kr=found.kr, H_incident=found.hm0_incident, H_reflected=found.hm0_reflected)
        if (end - start) * peak >= 100:
            middle = 0.5 * (start + end)
            halves = [float(between(*part).kr) for part in ((start, middle), (middle, end))]
            numbers.update(Kr_spread=_change(halves), Kr_halves=halves)
            if _change(halves) > max(0.05, 0.2 * found.kr):
                result.notes.append(
                    f"Kr {halves[0]:.2f} in the first half of the window, {halves[1]:.2f} in the "
                    "second: a longer run tells it better"
                )
    if recipe.reflection:
        result.reflection = numbers
    if not recipe.spurious or withheld:
        return
    if len(gauges) < 3:
        result.notes.append("free long waves: three gauges or more are needed")
        return
    lf, (bound, forward, back), usable = _long_waves(gauges, x, start, end, depth, peak)
    theory = bound_long_wave(f, np.where(found.valid, sea, 0.0), depth, 0.5 * peak, 3.0 * peak)
    low = f < 0.5 * peak
    hs = found.hm0_incident
    result.spurious = {
        "method": f"long waves below {0.5 * peak:.3g} Hz, {len(gauges)} gauges",
        "bound_theory": _hm0(f[low], theory[low]) / hs,
        "separated": bool(usable.sum() >= max(2, 0.6 * usable.size)),
    }
    result.data["long_waves"] = {
        "frequency": lf,
        "bound": bound,
        "free": forward,
        "free_reflected": back,
        "separated": usable,
        "theory_frequency": f[low],
        "theory": theory[low],
    }
    if result.spurious["separated"]:
        result.spurious.update(
            free_long=_hm0(lf[usable], forward[usable]) / hs,
            free_long_reflected=_hm0(lf[usable], back[usable]) / hs,
            bound=_hm0(lf[usable], bound[usable]) / hs,
        )
        ways = result.spurious["free_long"], result.spurious["free_long_reflected"]
        if ways[0] > 0.01 and ways[1] > 0.6 * ways[0]:
            result.notes.append(
                "the free long waves run back nearly as large as forth: the beach reflects them, "
                "and they stay in the tank"
            )
    else:
        result.notes.append(
            "free long waves not separated from the bound ones: the gauges are too near each "
            "other for the long waves"
        )


# ======================================================================== all of it
def suggested_gauges(waves: Waves, depth: float, section) -> list[float]:
    """Places x for wave gauges (P 51) that separate the reflection and the spurious
    waves of a tank: three as Mansard and Funke ask for (0, L/10, L/4), and more over
    half the beat length of the second harmonic, as far as the test section reaches."""
    low, high = section
    k = float(wavenumber(waves.frequency, depth)[0])
    length = 2.0 * math.pi / k
    free = float(wavenumber(2.0 * waves.frequency, depth)[0])
    beat = 2.0 * math.pi / max(abs(free - 2.0 * k), 1e-9)
    reach = min(max(0.6 * beat, 0.75 * length), 0.9 * (high - low))
    first = low + 0.05 * (high - low)
    places = [0.0, 0.1 * length, 0.25 * length]
    places += [f * reach for f in (0.35, 0.55, 0.8, 1.0) if f * reach > 0.3 * length]
    places = sorted(p for p in places if p <= reach + 1e-9)
    return [float(f"{first + p:.4g}") for p in places]


def _suggestion(result: Result, waves: Waves, depth: float) -> str:
    section = result.data.get("reach") or result.data.get("section")
    if not section:
        return "more gauges are needed"
    y = result.gauges[0]["y"] if result.gauges else 0.0
    places = suggested_gauges(waves, depth, section)
    if waves.regular:
        k = float(wavenumber(waves.frequency, depth)[0])
        free = float(wavenumber(2.0 * waves.frequency, depth)[0])
        if separate(places, np.ones(len(places)), [2 * k, free, -free])[2] > CONDITION:
            return "this tank is too short for that (long waves in shallow water)"
    return "gauges that do: " + "; ".join(f"P 51 {x:g} {y:g}" for x in places)


def _one_line(gauges: list[Gauge]) -> list[Gauge]:
    """The gauges on the line along x that has most of them (a basin has several)."""
    lines: dict[float, list[Gauge]] = {}
    for gauge in gauges:
        lines.setdefault(round(gauge.y, 6), []).append(gauge)
    line = max(lines.values(), key=len) if lines else []
    line = sorted(line, key=lambda g: g.x)
    return [g for i, g in enumerate(line) if i == 0 or g.x > line[i - 1].x + 1e-9]


def _energy_speed(waves: Waves, depth: float, current: float) -> float:
    """How fast the waves' energy runs over the bed, along a ``current`` (negative:
    against it); 0 when the current stops it."""
    omega = 2.0 * math.pi * waves.frequency
    k = doppler_wavenumber(omega, depth, current)
    if not math.isfinite(k):
        return 0.0
    kd2 = min(2 * k * depth, 700)
    return max(0.5 * (omega - current * k) / k * (1.0 + kd2 / math.sinh(kd2)) + current, 0.0)


def _arrival(gauges, waves: Waves, tank: Tank, depth: float) -> tuple[float, float]:
    """(when the waves' energy has passed the last gauge, when what the far end of the
    tank reflects is back at the first), from where they are made [s]."""
    ahead = _energy_speed(waves, depth, tank.current)
    ahead = ahead or _energy_speed(waves, depth, 0.0)
    behind = _energy_speed(waves, depth, -tank.current)
    x = [tank.direction * g.x for g in gauges]
    if tank.length is None:
        return (max(x) - min(x)) / ahead, float("inf")
    near, far = sorted(tank.direction * end for end in tank.length)
    back = (far - near) / ahead + (far - min(x)) / behind if behind > 0 else float("inf")
    return (max(x) - near) / ahead, back


def _window(result: Result, recipe: Recipe, waves: Waves, gauges, setup, tank, depth) -> bool:
    """The time window: from when the waves have passed the last gauge (regular waves:
    the last ten periods at most, a whole number of them) to the end."""
    last = min(float(g.time[-1]) for g in gauges)
    first = max(float(g.time[0]) for g in gauges)
    ramp = 0.0
    if setup.ctrl.int("B 101", 0) == 1:
        ramp = (setup.ctrl.value("B 102") or 1.0) * waves.period
    elif setup.ctrl.int("B 101", 0) == 2:
        ramp = setup.ctrl.value("B 102") or 0.0
    arrival, back = _arrival(gauges, waves, tank, depth)
    arrival += ramp + 2.0 * waves.period
    start = recipe.start if recipe.start is not None else max(first, arrival)
    end = min(recipe.end if recipe.end is not None else last, last)
    periods = (end - start) / waves.period
    if recipe.start is None and periods < 1.0 and end - first > 2 * waves.period:
        start = end - min(3, int((end - first) / waves.period)) * waves.period
        result.notes.append(
            f"the run ends at {end:.4g} s, before the waves have passed the last gauge "
            f"(about {arrival:.4g} s): no reflection or spurious waves given"
        )
        result.data["too_short"] = True
        periods = (end - start) / waves.period
    if periods < 1.0 - 1e-6:
        result.notes.append(f"no whole wave period between {start:.4g} and {end:.4g} s")
        return False
    if waves.regular:
        whole = int(periods + 1e-6)
        if recipe.start is None:
            whole = min(whole, 10)
        start = end - whole * waves.period
        if whole < 4:
            result.notes.append(
                f"only {whole} wave period{'s' if whole > 1 else ''} analysed: too few to see "
                "whether the waves have settled"
            )
    elif periods < 100:
        result.notes.append(f"{periods:.0f} peak periods: short for a spectrum (100 or more)")
    result.window = (float(start), float(end))
    # (regular waves: seen in the two halves of the window)
    if not waves.regular and recipe.start is None and back - start > 0.3 * (end - start):
        result.notes.append(
            f"waves reflected at the tank's end are back at the first gauge after about "
            f"{back:.4g} s: from {start:.4g} s on, the reflection is still building up"
        )
    return True


def _asked_for(gauges: list[Gauge], names: list[str]) -> list[Gauge]:
    known = {g.name.lower(): g for g in gauges}
    missing = [n for n in names if n.strip().lower() not in known]
    if missing:
        there = ", ".join(g.name for g in gauges) or "none"
        raise ValueError(f"no gauge {', '.join(missing)} (there: {there})")
    asked = {n.strip().lower() for n in names}
    used = [g for g in gauges if g.name.lower() in asked]
    if len({round(g.y, 6) for g in used}) > 1:
        raise ValueError("the gauges chosen are not on one line along x (their y differ)")
    return used


def _nearly_even(result: Result, tank: Tank, gauges: list[Gauge]) -> tuple[list[Gauge], float]:
    """No two gauges over the same depth: the most neighbours with nothing between them
    and depths within a fifth of each other, and their mean depth."""
    depths = [tank.depth_at(g.x) for g in gauges]
    best: tuple[int, int] = (0, 1)
    for low in range(len(gauges)):
        for high in range(low + 1, len(gauges) + 1):
            some = depths[low:high]
            ends = sorted((gauges[low].x, gauges[high - 1].x))
            between = any(t.start < ends[1] and t.end > ends[0] for t in tank.things)
            if between or min(some) <= 0 or max(some) > 1.2 * min(some):
                break
            if high - low > best[1] - best[0]:
                best = low, high
    held, some = gauges[slice(*best)], depths[slice(*best)]
    if len(held) > 1 and max(some) > 1.02 * min(some):
        result.notes.append(
            f"used: {_names(held)}, over a depth of {min(some):.3g} to {max(some):.3g} m: the "
            "numbers are rough"
        )
    elif len(held) < len(gauges):
        result.notes.append(
            "only one gauge in front of what stands in the tank"
            if tank.things
            else "no two gauges stand over the same depth"
        )
    return held, float(np.mean(some)) if min(some) > 0 else tank.depth


def _undisturbed(result: Result, tank: Tank, gauges: list[Gauge]) -> tuple[list[Gauge], float]:
    """The gauges that see the same waves, and the depth there: without the dead ones,
    in the first part of the tank of even depth with nothing in the water that holds
    three of them (else two)."""
    alive = []
    for gauge in gauges:
        inside = next((t for t in tank.things if t.start < gauge.x < t.end), None)
        if inside is not None:
            result.notes.append(f"{gauge.name} left out: it is in the {inside.name}")
        elif float(np.ptp(gauge.eta)) <= 0.0:
            result.notes.append(f"{gauge.name} left out: it shows no waves (dry, or in a solid?)")
        else:
            alive.append(gauge)
    if not alive:
        return gauges, tank.depth
    if not tank.reaches:
        return alive, tank.depth
    groups = [(r, [g for g in alive if r.holds(g.x)]) for r in tank.reaches]
    enough = [g for g in groups if len(g[1]) > 2] or [g for g in groups if len(g[1]) == 2]
    if not enough:
        return _nearly_even(result, tank, alive)
    reach, held = enough[0]
    result.data["reach"] = (reach.start, reach.end)
    if len(held) < len(alive):
        result.notes.append(f"used: {_names(held)}, {tank.why(reach)}")
    elif reach is not tank.reaches[0]:
        result.notes.append(
            f"the gauges stand behind what the waves meet first, {tank.why(reach)}: the "
            "reflection is that of what comes after them"
        )
    return held, reach.depth


def analyse(folder: str | Path, recipe: Recipe | None = None) -> Result:
    """The spectra, reflection and spurious waves of a wave tank run in ``folder``
    (module doc). Raises ``ValueError`` when there is nothing to analyse (no waves in
    ctrl.txt, no gauges or lines)."""
    recipe = recipe or Recipe()
    folder = Path(folder).expanduser().resolve()
    setup = _setup(folder)
    result = Result(str(folder), folder.name, solver=setup.solver)
    gauges = read_gauges(folder, setup.solver)
    result.source = "wave gauges (P 51)"
    line = _one_line(gauges)
    tank = read_tank(setup, line[0].y if line else None)
    depth = recipe.depth if recipe.depth > 0 else tank.depth
    if depth <= 0:
        raise ValueError("the water depth is not known (F 60, B 94): give it")
    waves = generated_waves(setup, depth, recipe)
    if waves is None:
        raise ValueError(_no_waves(setup))
    if tank.length is None and recipe.depth <= 0 and not setup.ctrl.value("B 94"):
        result.notes.append(f"no control.txt: the bed is taken at z = 0, the depth {depth:g} m")
    section = tank.section
    result.data["section"] = section
    if tank.reaches:
        result.data["reach"] = (tank.reaches[0].start, tank.reaches[0].end)
    if recipe.gauges:
        used = _asked_for(gauges, recipe.gauges)
        if recipe.depth <= 0:
            depth = next((r.depth for r in tank.reaches if r.holds(used[0].x)), depth)
    else:
        slack = 1e-3 * (section[1] - section[0]) if section else 0.0
        used = _one_line(
            [g for g in gauges if not section or section[0] - slack <= g.x <= section[1] + slack]
        )
        if len(used) < 3:
            reach = tank.reaches[0] if tank.reaches else None
            line = read_line_gauges(
                folder, setup.solver, (reach.start, reach.end) if reach else section
            )
            if line:
                used = line
                result.source = "free surface line (P 52)"
                gauges = gauges or line[:: max(len(line) // 6, 1)]
        if gauges and not used:
            used = _one_line(gauges)
            result.notes.append("no gauge between the generation zone and the beach: all are used")
        if used:
            used, near = _undisturbed(result, tank, used)
            depth = depth if recipe.depth > 0 else near
    if not gauges:
        raise ValueError("no wave gauges (P 51) or free surface lines (P 52) written")
    used = sorted(used, key=lambda g: tank.direction * g.x)
    if waves.seen:
        waves.period = _seen_peak(used)
        result.notes.append(
            f"ctrl.txt gives no wave period: the peak of the gauges' spectra, {waves.period:.4g} s"
        )
    elif waves.regular:
        last = min(float(g.time[-1]) for g in used)
        if not waves.exact:
            waves.period = _found_period(used, last - 6 * waves.period, last, waves.period)
        elif recipe.period <= 0:
            seen = _seen_period(used, last - 10 * waves.period, last, waves.period)
            if seen != waves.period:
                result.notes.append(
                    f"the gauges show waves of {seen:.4g} s, not the {waves.period:.4g} s of "
                    "ctrl.txt (a ship's frame?): analysed with theirs"
                )
                waves.period = seen
                tank.moving = True
    _changed_since(result, folder, setup.solver)
    result.waves, result.regular = waves.describe(), waves.regular
    result.height, result.period, result.depth = waves.height, waves.period, depth
    if not _window(result, recipe, waves, used, setup, tank, depth):
        return result
    _gauge_rows(result, recipe, waves, gauges, used)
    if result.data.get("too_short"):
        return result
    if waves.regular:
        _regular(result, recipe, waves, used, tank, depth)
    else:
        _irregular(result, recipe, waves, used, tank, depth)
    return result


def _changed_since(result: Result, folder: Path, solver: str) -> None:
    """Says so when ctrl.txt is newer than the gauges: the numbers of ctrl.txt may not
    be those of the run."""
    written = _gauge_file(folder, solver)
    try:
        if written and (folder / "ctrl.txt").stat().st_mtime > (written.written() or 0) + 60:
            result.notes.append("ctrl.txt was changed after this run: is it still its set-up?")
    except OSError:
        pass


def _gauge_rows(result: Result, recipe: Recipe, waves: Waves, gauges, used) -> None:
    """Spectrum and wave parameters of every gauge over the window."""
    start, end = result.window
    parts = 1
    if not waves.regular:
        parts = int(np.clip(2 * (end - start) * waves.frequency / 20.0 - 1, 1, 64))
    names = {g.name for g in used}
    curves = []
    for gauge in gauges:
        if _inside(gauge, start, end) is None:
            continue
        f, s = spectrum(gauge.time, gauge.eta, parts, start, end)
        p = wave_parameters(f, s, low=0.0 if waves.regular else 0.5 * waves.frequency)
        z = zero_crossing(gauge.time, gauge.eta, start, end)
        curves.append((gauge.name, f, s))
        result.gauges.append(
            {
                "name": gauge.name,
                "x": gauge.x,
                "y": gauge.y,
                "Hm0": p.hm0,
                "Tp": p.tp,
                "Tm01": p.tm01,
                "Tm02": p.tm02,
                "H13": z.h13,
                "Hmax": z.hmax,
                "Tmean": z.tmean,
                "waves": z.n,
                "used": gauge.name in names,
            }
        )
    if recipe.spectra:
        result.data["spectra"] = curves


# ======================================================================== files
def write_result(result: Result, folder: str | Path, recipe: Recipe | None = None) -> list[Path]:
    """``nwt.json`` (all the numbers, with the recipe) and ``gauges.csv``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = result.to_dict()
    if recipe is not None:
        data["recipe"] = recipe.to_dict()
    written = [folder / RESULT_FILE]
    if result.gauges:
        table = folder / "gauges.csv"
        names = list(dict.fromkeys(k for row in result.gauges for k in row))
        with open(table, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, names, restval="")
            writer.writeheader()
            writer.writerows([_plain(r) for r in result.gauges])
        written.append(table)
    # last, and in one piece: there is a result when all of it is there
    temporary = written[0].with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    temporary.replace(written[0])
    return written


def read_result(case: str | Path) -> Result | None:
    """What an earlier post-processing of a case found (its nwt.json), or None."""
    return _read_result(case)[0]


def _read_result(case: str | Path) -> tuple[Result | None, dict]:
    path = Path(case).expanduser() / POST_FOLDER / RESULT_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        result = Result.from_dict(data)
        result.case, result.name = str(path.parents[1]), path.parents[1].name  # (moved since?)
        return result, data.get("recipe") or {}
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return None, {}


def up_to_date(case: str | Path, recipe: Recipe) -> bool:
    """Whether a case was post-processed as the ``recipe`` says after its last run and
    the last change of its input files."""
    result, made_with = _read_result(case)
    if result is None or made_with != json.loads(json.dumps(recipe.to_dict())):
        return False
    return is_current(result)


def is_current(result: Result) -> bool:
    """Whether a result read from a case is of its last run and input files."""
    folder = Path(result.case)
    try:
        made = (folder / POST_FOLDER / RESULT_FILE).stat().st_mtime
        if any(not (folder / POST_FOLDER / name).is_file() for name in result.files):
            return False
        looked = [folder / "ctrl.txt", folder / "control.txt"]
        for output in folder.glob("REEF3D_*"):
            looked.append(output)  # (a folder is newer with a new file in it)
            if output.name.endswith(("_WSF", "_WSFLINE", "_Log")):
                looked += output.glob("*.dat")
        looked += (folder / "LAGOON_Gauges").glob("*.dat")  # (lines drawn since)
        return all(path.stat().st_mtime <= made for path in looked if path.exists())
    except OSError:
        return False


def write_table(results: list[Result], path: str | Path) -> Path:
    """A row per case as CSV or as Excel (.xlsx): the wave tanks (:data:`COLUMNS`), and the
    discharges and the flooded land (:func:`lagoonviz.core.flood.table`), on a sheet of
    their own, or beside the CSV when there are both (:func:`flood_table`)."""
    from lagoonviz.core import flood

    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    excel = path.suffix.lower() == ".xlsx"
    floods = [r for r in results if flood.has_flood(r)]
    tanks = [r for r in results if r.waves or not flood.has_flood(r)]
    if floods and not excel:
        beside = flood_table(results, path)
        _write_csv(*flood.table(floods), beside)
        if beside == path:
            return path
    rows = [{k: _plain(v) for k, v in result.row().items()} for result in tanks]
    if excel:
        from openpyxl import Workbook
        from openpyxl.styles import Font

        book = Workbook()
        if floods:
            _flood_sheet(book, *flood.table(floods))
        if not tanks:
            book.remove(book.worksheets[0])
            book.save(path)
            return path
        sheet = book.worksheets[0]
        sheet.title = "Wave tanks"
        sheet.append(list(COLUMNS))
        for row in rows:
            sheet.append([row[k] for k in COLUMNS])
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            if "/" in cell.value and "+/-" not in cell.value or "lost" in cell.value:
                for below in sheet[cell.column_letter][1:]:
                    below.number_format = "0.0%"
        sheet.freeze_panes = "B2"
        for letter, width in (
            ("A", 28),
            ("B", 34),
            (sheet.cell(1, len(COLUMNS)).column_letter, 90),
        ):
            sheet.column_dimensions[letter].width = width
        book.save(path)
        return path
    _write_csv(COLUMNS, [[row[k] for k in COLUMNS] for row in rows], path)
    return path


def flood_table(results: list[Result], path: str | Path) -> Path:
    """Where the CSV of the discharges and the flooded land goes: ``path`` itself, or with
    wave tanks among the cases ``<name>-flood.csv`` beside it."""
    path = Path(path).expanduser()
    if any(r.waves or not (r.flows or r.flood) for r in results):
        return path.with_name(f"{path.stem}-flood{path.suffix}")
    return path


def _write_csv(columns, rows, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:  # (-sig: for Excel)
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])


def _flood_sheet(book, columns, rows) -> None:
    from openpyxl.styles import Alignment, Font

    sheet = book.create_sheet("Discharge and flood")
    sheet.append(list(columns))
    for row in rows:
        sheet.append(list(row))
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        wide = 28 if cell.column == 1 else 90 if cell.value == "notes" else 16
        sheet.column_dimensions[cell.column_letter].width = wide
        for below in sheet[cell.column_letter][1:]:
            if isinstance(below.value, float):
                digits = 3 - math.floor(math.log10(abs(below.value) or 1.0))  # (four figures)
                below.number_format = "#,##0" + "." * (digits > 0) + "0" * min(max(digits, 0), 6)
    sheet.freeze_panes = "B2"


__all__ = [
    "COLUMNS",
    "POST_FOLDER",
    "Gauge",
    "Recipe",
    "Result",
    "Waves",
    "analyse",
    "bound_long_wave",
    "difference_coefficient",
    "harmonics",
    "is_current",
    "picture_times",
    "read_result",
    "doppler_wavenumber",
    "flood_table",
    "fit_train",
    "separate",
    "suggested_gauges",
    "up_to_date",
    "write_result",
    "write_table",
]
