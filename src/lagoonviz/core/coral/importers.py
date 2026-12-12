# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A monopile turbine for the builder from the files that describe a turbine (no Qt).

- :func:`from_openfast`: OpenFAST's input files of a turbine on a monopile, from
  the ``.fst`` (or ElastoDyn's main file): the tower from ElastoDyn's tower table
  (mass per length and fore-aft stiffness, its adjustment factors), the pile from
  SubDyn (circular members, steel, the transition piece's mass, clamped at its
  reaction joint), the water depth from SeaState or HydroDyn, the RNA lumped into
  one rigid body from ElastoDyn: nacelle, yaw bearing, hub and blades (their mass
  per length from the blade file) with their centres of mass and inertias.
- :func:`from_windio`: a windIO turbine (the IEA Wind reference turbines'
  ``.yaml``): the tower's and the pile's diameters and wall thicknesses along their
  axis, the steel, the outfitting factor and the transition piece's mass. windIO
  has no nacelle mass, so the RNA is kept from the model given (or set from the
  OpenFAST files); the water depth comes from its ``environment`` when it has one.

Both return a :class:`~.monopile.Monopile` and notes of what was assumed::

    model, notes = from_openfast("IEA-22-280-RWT-Monopile/IEA-22-280-RWT-Monopile.fst")
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from lagoonviz.core.coral.monopile import Monopile, Rna, Station, Steel


class ImportError_(ValueError):
    """The files do not describe a monopile turbine the builder can take."""


# ------------------------------------------------------------------- OpenFAST
def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _keys(lines: list[str]) -> dict[str, str]:
    """OpenFAST's "value  Key  - description" lines: key -> value (quotes off)."""
    found = {}
    for line in lines:
        words = line.split()
        if (
            len(words) >= 2
            and words[1][:1].isalpha()
            and not words[0][:1].isalpha()
            or (len(words) >= 2 and words[0].startswith('"'))
        ):
            found.setdefault(words[1], words[0].strip('"'))
        elif (
            len(words) >= 2
            and words[0].lower() in ("true", "false", "default")
            and words[1][:1].isalpha()
        ):
            found.setdefault(words[1], words[0])
    return found


def _num(keys: dict[str, str], key: str, default: float | None = None) -> float:
    value = keys.get(key)
    if value is None or value.lower() == "default":
        if default is None:
            raise ImportError_(f"{key} is missing")
        return default
    return float(value)


def _table(lines: list[str], title: str, skip: int = 2, columns: int = 0) -> np.ndarray:
    """The numbers under the line that contains ``title`` (after ``skip`` header lines)."""
    start = next((i for i, line in enumerate(lines) if title in line), None)
    if start is None:
        return np.zeros((0, max(columns, 1)))
    rows = []
    for line in lines[start + 1 + skip :]:
        words = line.split()
        try:
            row = [float(w) for w in words[: columns or len(words)]]
        except ValueError:
            break
        if not row:
            break
        rows.append(row)
    return np.asarray(rows, float)


def _counted(lines: list[str], key: str, skip: int = 2) -> list[list[str]]:
    """The rows of a SubDyn table whose count is on the line of ``key``."""
    for i, line in enumerate(lines):
        words = line.split()
        if len(words) >= 2 and words[1] == key:
            n = int(float(words[0]))
            return [lines[i + 1 + skip + k].split() for k in range(n)]
    return []


def _subdyn(path: Path) -> tuple[list[Station], Steel, float, float]:
    """The pile's stations, the steel, the transition piece's mass and the lowest
    joint's height (the seabed, where SubDyn clamps the pile)."""
    lines = _lines(path)
    joints = {int(r[0]): float(r[3]) for r in _counted(lines, "NJoints") if r}
    members = _counted(lines, "NMembers")
    props = {}
    start = next((i for i, line in enumerate(lines) if "CIRCULAR BEAM" in line.upper()), None)
    if start is not None:
        n = int(float(lines[start + 1].split()[0]))
        for k in range(n):
            r = lines[start + 4 + k].split()
            props[int(r[0])] = [float(x) for x in r[1:6]]  # E, G, rho, D, t
    if not joints or not members or not props:
        raise ImportError_(f"{path.name}: no joints, members or circular sections")
    pieces = []
    for r in members:
        j1, j2, p1, p2 = int(r[1]), int(r[2]), int(r[3]), int(r[4])
        if r[5].lower() not in ("1", "1c"):
            continue
        za, zb = joints[j1], joints[j2]
        if za > zb:
            za, zb, p1, p2 = zb, za, p2, p1
        pieces.append((za, zb, props[p1], props[p2]))
    pieces.sort()
    stations: list[Station] = []
    for za, zb, pa, pb in pieces:
        a, b = Station(za, pa[3], pa[4]), Station(zb, pb[3], pb[4])
        last = stations[-1] if stations else None
        if (
            last
            and abs(last.z - a.z) < 1e-9
            and abs(last.D - a.D) < 1e-6
            and abs(last.t - a.t) < 1e-6
        ):
            stations.append(b)
        else:
            stations += [a, b]
    E, G, rho = pieces[0][2][:3]
    tp = 0.0
    top_joint = max(joints, key=joints.get)
    for r in _counted(lines, "NCmass"):
        if r and int(r[0]) == top_joint:
            tp += float(r[1])
    return stations, Steel(E, G, rho), tp, min(joints.values())


def _blade_mass(
    path: Path, hub_r: float, tip_r: float, precone: float
) -> tuple[float, float, float]:
    """One blade: mass, first and second moment about the apex (kg, kg m, kg m2)."""
    lines = _lines(path)
    keys = _keys(lines)
    table = _table(lines, "DISTRIBUTED BLADE PROPERTIES", 2)
    if table.shape[0] < 2 or table.shape[1] < 4:
        raise ImportError_(f"{path.name}: no distributed blade properties")
    adjust = _num(keys, "AdjBlMs", 1.0)
    r = hub_r + table[:, 0] * (tip_r - hub_r)
    m = table[:, 3] * adjust
    c = math.cos(math.radians(precone))
    mass = float(np.trapezoid(m, r))
    first = float(np.trapezoid(m * r, r))
    second = float(np.trapezoid(m * (r * c) ** 2, r))
    return mass, first, second


def from_openfast(path: str | Path, model: Monopile | None = None) -> tuple[Monopile, list[str]]:
    """The monopile turbine of an OpenFAST model (module doc); ``model`` gives what
    OpenFAST does not (the position in the case, the wave loads, damping, time)."""
    path = Path(path).expanduser()
    notes: list[str] = []
    model = (model or Monopile()).copy()
    lines = _lines(path)
    keys = _keys(lines)
    folder = path.parent

    def find(key: str) -> Path | None:
        value = keys.get(key, "")
        if not value or value.lower() in ("unused", "none"):
            return None
        found = (folder / value).resolve()
        return found if found.is_file() else None

    if "EDFile" in keys:  # the .fst
        ed = find("EDFile")
        sub = find("SubFile")
        sea = find("SeaStFile") or find("HydroFile")
        if ed is None:
            raise ImportError_(f"{path.name}: ElastoDyn's file {keys['EDFile']} not found")
        source = path.name
    else:
        ed, sub, sea, source = path, None, None, path.name
    ed_lines = _lines(ed)
    e = _keys(ed_lines)
    ed_dir = ed.parent
    # ---- the tower
    twr = (ed_dir / e.get("TwrFile", "")).resolve()
    if not twr.is_file():
        raise ImportError_(f"{ed.name}: the tower file {e.get('TwrFile')} not found")
    twr_lines = _lines(twr)
    tk = _keys(twr_lines)
    table = _table(twr_lines, "DISTRIBUTED TOWER PROPERTIES", 2)
    if table.shape[0] < 2 or table.shape[1] < 3:
        raise ImportError_(f"{twr.name}: no distributed tower properties")
    top, base = _num(e, "TowerHt"), _num(e, "TowerBsHt")
    steel = model.steel
    # ---- the pile
    if sub is not None:
        pile, steel, tp, lowest = _subdyn(sub)
        model.pile, model.steel, model.tp_mass = pile, steel, tp
        model.foundation.kind = "clamped"
        notes.append(
            f"pile from {sub.name}: {len(pile)} stations, clamped at z = {lowest:g} m as in SubDyn"
        )
    else:
        lowest = None
        notes.append("no SubDyn file: the pile is kept as it was")
    model.tower = []
    for f, m, ei in table[:, :3]:
        m *= _num(tk, "AdjTwMa", 1.0)
        ei *= _num(tk, "AdjFASt", 1.0)
        D = 2 * math.sqrt(2 * steel.rho * ei / (steel.E * m))
        model.tower.append(Station(base + f * (top - base), D, 0.0, m, ei))
    model.outfitting = 1.0
    notes.append(
        f"tower from {twr.name}: {len(model.tower)} stations of mass per length and fore-aft "
        "stiffness (the side-to-side stiffness is taken equal)"
    )
    # ---- the water depth
    depth = None
    if sea is not None:
        sk = _keys(_lines(sea))
        if "WtrDpth" in sk and sk["WtrDpth"].lower() != "default":
            depth = float(sk["WtrDpth"])
    if depth is None and lowest is not None:
        depth = -lowest
    if depth is not None:
        model.water_depth = depth
    else:
        notes.append("no water depth in the files: kept as it was")
    # ---- the RNA, lumped
    model.rna, rna_note = _rna(e, ed_dir)
    notes.append(rna_note)
    model.source = f"OpenFAST: {source}"
    return model, notes


def _rna(e: dict[str, str], folder: Path) -> tuple[Rna, str]:
    """ElastoDyn's nacelle, yaw bearing, hub and blades as one rigid body."""
    tilt = math.radians(_num(e, "ShftTilt", 0.0))
    overhang = _num(e, "OverHang", 0.0)
    twr2shft = _num(e, "Twr2Shft", 0.0)
    apex = (overhang * math.cos(tilt), twr2shft + overhang * math.sin(tilt))
    axis = (math.cos(tilt), -math.sin(tilt))  # downwind along the shaft
    parts = []  # (mass, x, z, Ixx, Iyy, Izz) about the part's own centre
    nac = _num(e, "NacMass", 0.0)
    if nac > 0:
        nx, nz = _num(e, "NacCMxn", 0.0), _num(e, "NacCMzn", 0.0)
        ny = _num(e, "NacCMyn", 0.0)
        own = max(_num(e, "NacYIner", 0.0) - nac * (nx**2 + ny**2), 0.0)
        parts.append((nac, nx, nz, own, own, own))
    yaw = _num(e, "YawBrMass", 0.0)
    if yaw > 0:
        parts.append((yaw, 0.0, 0.0, 0.0, 0.0, 0.0))
    hub = _num(e, "HubMass", 0.0)
    hub_j = _num(e, "HubIner", 0.0)
    hub_cm = _num(e, "HubCM", 0.0)
    if hub > 0:
        parts.append(
            (
                hub,
                apex[0] + hub_cm * axis[0],
                apex[1] + hub_cm * axis[1],
                hub_j,
                hub_j / 2,
                hub_j / 2,
            )
        )
    blades = int(_num(e, "NumBl", 3))
    blade_note = "no blade file"
    blade_file = (folder / e.get("BldFile1", e.get("BldFile(1)", ""))).resolve()
    if blade_file.is_file():
        precone = _num(e, "PreCone(1)", 0.0)
        mb, first, second = _blade_mass(blade_file, _num(e, "HubRad"), _num(e, "TipRad"), precone)
        shift = first / mb * math.sin(math.radians(precone)) if mb > 0 else 0.0
        J = blades * second
        parts.append(
            (blades * mb, apex[0] + shift * axis[0], apex[1] + shift * axis[1], J, J / 2, J / 2)
        )
        blade_note = f"{blades} blades of {mb / 1000:.1f} t ({blade_file.name})"
    mass = sum(p[0] for p in parts)
    if mass <= 0:
        return Rna(), "ElastoDyn gives no RNA mass"
    cx = sum(p[0] * p[1] for p in parts) / mass
    cz = sum(p[0] * p[2] for p in parts) / mass
    Ixx = sum(p[3] + p[0] * (p[2] - cz) ** 2 for p in parts)
    Iyy = sum(p[4] + p[0] * ((p[1] - cx) ** 2 + (p[2] - cz) ** 2) for p in parts)
    Izz = sum(p[5] + p[0] * (p[1] - cx) ** 2 for p in parts)
    note = (
        f"RNA as one rigid body: {mass / 1000:.1f} t (nacelle {nac / 1000:.1f} t, yaw bearing "
        f"{yaw / 1000:.1f} t, hub {hub / 1000:.1f} t, {blade_note}), centre of mass {cx:.2f} m "
        f"downwind and {cz:.2f} m above the tower top; the rotor parked"
    )
    return Rna(mass, cx, cz, Ixx, Iyy, Izz), note


# --------------------------------------------------------------------- windIO
def _along(part: dict, quantity: dict) -> np.ndarray:
    """A windIO quantity (grid, values) at the grid of the part's reference axis."""
    grid = np.asarray(part["reference_axis"]["z"]["grid"], float)
    return np.interp(
        grid, np.asarray(quantity["grid"], float), np.asarray(quantity["values"], float)
    )


def _stations(part: dict) -> list[Station]:
    z = np.asarray(part["reference_axis"]["z"]["values"], float)
    shape = part.get("outer_shape") or part.get("outer_shape_bem") or {}
    structure = part.get("structure") or part.get("internal_structure_2d_fem") or {}
    D = _along(part, shape["outer_diameter"])
    t = np.zeros_like(z)
    for layer in structure.get("layers", []):
        t = t + _along(part, layer["thickness"])
    return [Station(float(a), float(b), float(c)) for a, b, c in zip(z, D, t, strict=True)]


def from_windio(
    path: str | Path, model: Monopile | None = None, water_depth: float | None = None
) -> tuple[Monopile, list[str]]:
    """The monopile turbine of a windIO file (module doc)."""
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - PyYAML is common, not required
        raise ImportError_("reading windIO needs PyYAML (pip install pyyaml)") from error
    path = Path(path).expanduser()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    parts = data.get("components", {})
    if "tower" not in parts or "monopile" not in parts:
        raise ImportError_(f"{path.name}: no tower and monopile in its components")
    model = (model or Monopile()).copy()
    notes = []
    model.tower = _stations(parts["tower"])
    model.pile = _stations(parts["monopile"])
    layers = (
        parts["tower"].get("structure") or parts["tower"].get("internal_structure_2d_fem") or {}
    ).get("layers", [])
    material = layers[0].get("material") if layers else "steel"
    for m in data.get("materials", []):
        if m.get("name") == material:
            model.steel = Steel(float(m["E"]), float(m["G"]), float(m["rho"]))
    structure = (
        parts["tower"].get("structure") or parts["tower"].get("internal_structure_2d_fem") or {}
    )
    model.outfitting = float(structure.get("outfitting_factor", 1.0))
    model.tp_mass = float(parts["monopile"].get("transition_piece_mass", 0.0))
    depth = water_depth
    environment = data.get("environment") or {}
    if environment.get("water_depth"):
        depth = float(environment["water_depth"])
    if depth is not None:
        model.water_depth = depth
    else:
        notes.append(f"windIO gives no water depth: {model.water_depth:g} m kept")
    toe = model.pile[0].z
    if toe < -model.water_depth - 1e-6:
        notes.append(
            f"the pile reaches z = {toe:g} m, {-model.water_depth - toe:.1f} m into the soil: "
            "clamped at the seabed unless a soil is chosen"
        )
    notes.append(
        f"tower from {path.name}: {len(model.tower)} stations, outfitting factor "
        f"{model.outfitting:g}; "
        "windIO has no nacelle mass: the RNA is kept as it was"
    )
    model.source = f"windIO: {path.name}"
    return model, notes


def import_turbine(path: str | Path, model: Monopile | None = None) -> tuple[Monopile, list[str]]:
    """A turbine from OpenFAST (.fst, .dat) or windIO (.yaml, .yml) files."""
    suffix = Path(path).suffix.lower()
    if suffix in (".yaml", ".yml"):
        return from_windio(path, model)
    return from_openfast(path, model)
