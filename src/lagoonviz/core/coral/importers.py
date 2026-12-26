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
  On a jacket (SubDyn with more than one reaction joint, or members not in one
  line) a :class:`~.jacket.Jacket` given member by member: SubDyn's circular
  members between its joints (NDiv elements each, its Craig-Bampton modes as
  CORAL's superelement), clamped at the reaction joints, the interface joints on
  the transition piece (ElastoDyn's platform mass and inertia, SubDyn's
  concentrated masses there); HydroDyn's simple coefficients, marine growth and
  filled members (the members cut where the growth starts and ends).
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

from lagoonviz.core.coral.floating import WAMIT_EXTENSIONS, Floating, Line, LineType
from lagoonviz.core.coral.jacket import Jacket, Member
from lagoonviz.core.coral.monopile import Monopile, Rotor, Station, Steel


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


def _circular(lines: list[str]) -> dict[int, list[float]]:
    props = {}
    start = next((i for i, line in enumerate(lines) if "CIRCULAR BEAM" in line.upper()), None)
    if start is not None:
        n = int(float(lines[start + 1].split()[0]))
        for k in range(n):
            r = lines[start + 4 + k].split()
            props[int(r[0])] = [float(x) for x in r[1:6]]  # E, G, rho, D, t
    return props


def _is_jacket(path: Path) -> bool:
    """SubDyn's structure is more than one pile: several reaction joints, or
    members out of one vertical line."""
    lines = _lines(path)
    if len(_counted(lines, "NReact")) > 1:
        return True
    xy = {(round(float(r[1]), 3), round(float(r[2]), 3)) for r in _counted(lines, "NJoints") if r}
    return len(xy) > 1


def _hydrodyn_members(path: Path | None):
    """HydroDyn's simple coefficients (Cd, CdMG, Ca, CaMG), marine growth (z,
    thickness, density, rising z), the filled members (as pairs of their joints'
    points) and the fill's density and free surface, and notes."""
    coef, growth, filled, fill_rho, fill_z, notes = (1.0, 1.0, 1.0, 1.0), [], set(), 1025.0, 0.0, []
    if path is None:
        return (
            coef,
            growth,
            filled,
            fill_rho,
            fill_z,
            ["no HydroDyn file: Cd 1, Ca 1, no marine growth"],
        )
    lines = _lines(path)
    k = next(
        (i for i, line in enumerate(lines) if "SIMPLE CYLINDRICAL-MEMBER" in line.upper()), None
    )
    if k is not None:
        c = [float(x) for x in lines[k + 3].split()[:4]]
        coef = (c[0], c[1], c[2], c[3])
    joints = {
        int(r[0]): (float(r[1]), float(r[2]), float(r[3])) for r in _counted(lines, "NJoints") if r
    }
    members = {int(r[0]): (int(r[1]), int(r[2]), r) for r in _counted(lines, "NMembers") if r}
    if any(len(r) > 8 and r[8] != "1" for _a, _b, r in members.values()):
        notes.append("HydroDyn's depth- or member-based coefficients: the simple ones are taken")
    growth = sorted(
        (float(r[0]), float(r[1]), float(r[2])) for r in _counted(lines, "NMGDepths") if r
    )
    for r in _counted(lines, "NFillGroups"):
        n = int(r[0])
        for mid in r[1 : 1 + n]:
            if int(mid) in members:
                a, b, _r = members[int(mid)]
                filled.add(frozenset((_point(joints[a]), _point(joints[b]))))
        fill_z = float(r[1 + n])
        fill_rho = 1025.0 if r[2 + n].strip('"').upper() == "DEFAULT" else float(r[2 + n])
    return coef, growth, filled, fill_rho, fill_z, notes


def _hydrodyn_conventions(hydro: Path | None, sea: Path | None) -> tuple[bool, bool, str]:
    """HydroDyn's end-face pressure (an AxCp of its axial coefficients above 0) and
    SeaState's stretching (WaveStMod 0: none): CORAL's end_pressure and wet_to_swl, and
    the note's part."""
    end_pressure = False
    if hydro is not None:
        rows = _counted(_lines(hydro), "NAxCoef")
        end_pressure = any(len(r) > 3 and float(r[3]) > 0 for r in rows if r)
    wet_to_swl = False
    if sea is not None:
        keys = _keys(_lines(sea))
        try:
            wet_to_swl = int(float(keys.get("WaveStMod", "1"))) == 0
        except ValueError:
            wet_to_swl = False
    parts = [
        p
        for p, on in (
            ("the waves' pressure on the end faces (AxCp)", end_pressure),
            ("loads up to the still water level (WaveStMod 0)", wet_to_swl),
        )
        if on
    ]
    return end_pressure, wet_to_swl, "; HydroDyn's " + ", ".join(parts) if parts else ""


def _point(p) -> tuple:
    return tuple(round(float(c), 3) for c in p)


def _growth_at(growth: list[tuple[float, float, float]], z: float) -> tuple[float, float]:
    """HydroDyn's marine growth at z: linear between its depths, none outside."""
    if len(growth) < 2 or z < growth[0][0] or z > growth[-1][0]:
        return 0.0, 0.0
    zs = [g[0] for g in growth]
    return (
        float(np.interp(z, zs, [g[1] for g in growth])),
        float(np.interp(z, zs, [g[2] for g in growth])),
    )


def _subdyn_jacket(path: Path, hydro: Path | None) -> tuple[list[Member], dict, list[str]]:
    """SubDyn's jacket as members (module doc): the members, the settings (NDiv,
    modes, the concentrated masses on the interface joints) and notes."""
    lines = _lines(path)
    joints = {
        int(r[0]): (float(r[1]), float(r[2]), float(r[3])) for r in _counted(lines, "NJoints") if r
    }
    members = _counted(lines, "NMembers")
    props = _circular(lines)
    if not joints or not members or not props:
        raise ImportError_(f"{path.name}: no joints, members or circular sections")
    react = {int(r[0]): r for r in _counted(lines, "NReact") if r}
    interf = {int(r[0]) for r in _counted(lines, "NInterf") if r}
    keys = _keys(lines)
    notes = []
    if any(len(r) > 7 and r[7].strip('"') for r in react.values()):
        notes.append("SubDyn's soil-structure files: the reaction joints are clamped")
    if any("0" in r[1:7] for r in react.values()):
        notes.append("reaction joints with free DOFs in SubDyn: clamped here")
    coef, growth, filled, fill_rho, fill_z, hnotes = _hydrodyn_members(hydro)
    notes += hnotes
    out: list[Member] = []
    skipped = []
    levels = [g[0] for g in growth]
    for r in members:
        mid, j1, j2, p1, p2, mtype = int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), r[5]
        if mtype.lower() not in ("1", "1c") or p1 not in props:
            skipped.append(f"{mid} ({mtype})")
            continue
        E, G, rho, D, t = props[p1]
        if p2 != p1:
            notes.append(f"member {mid}: tapered in SubDyn, the first section taken")
        a, b = np.asarray(joints[j1]), np.asarray(joints[j2])
        is_filled = frozenset((_point(a), _point(b))) in filled
        cuts = {0.0, 1.0}
        for z in levels + ([fill_z] if is_filled else []):
            if (a[2] - z) * (b[2] - z) < 0:
                cuts.add((z - a[2]) / (b[2] - a[2]))
        cuts = sorted(cuts)
        for k in range(len(cuts) - 1):
            pa, pb = a + cuts[k] * (b - a), a + cuts[k + 1] * (b - a)
            zc = 0.5 * (pa[2] + pb[2])
            tg, rg = _growth_at(growth, zc)
            m = Member(
                f"m{mid}" if len(cuts) == 2 else f"m{mid}_{k + 1}",
                [float(c) for c in pa],
                [float(c) for c in pb],
                D,
                t,
                E,
                G,
                rho,
                growth=float(tg),
                growth_rho=rg or 1100.0,
                filled=bool(is_filled and zc < fill_z),
                Cd=coef[1] if tg > 0 else coef[0],
                Ca=coef[3] if tg > 0 else coef[2],
            )
            if k == 0:
                m.end1 = "ground" if j1 in react else ("tp" if j1 in interf else "")
            if k == len(cuts) - 2:
                m.end2 = "ground" if j2 in react else ("tp" if j2 in interf else "")
            out.append(m)
    if skipped:
        notes.append(
            "members left out (CORAL's import takes circular beams): " + ", ".join(skipped)
        )
    cmass = 0.0
    for r in _counted(lines, "NCmass"):
        if r and int(r[0]) in interf:
            cmass += float(r[1])
        elif r:
            notes.append(f"SubDyn's concentrated mass at joint {r[0]} left out (not on the TP)")
    settings = {
        "ndiv": int(_num(keys, "NDiv", 1.0)),
        "modes": int(_num(keys, "Nmodes", 0.0)),
        "zeta": _num(keys, "JDampings", 1.0) if "JDampings" in keys else 1.0,
        "cmass": cmass,
        "fill_rho": fill_rho,
        "steel": props[min(props)][:3],
    }
    grown = sum(1 for m in out if m.growth > 0)
    notes.append(
        f"jacket from {path.name}: {len(out)} members ({len(members)} in SubDyn"
        + (f", cut where the marine growth starts and ends: {grown} with growth" if grown else "")
        + f"), {settings['ndiv']} elements each, clamped at {len(react)} reaction joints, "
        f"{len(interf)} interface joints on the transition piece; Morison Cd {coef[0]:g}, "
        f"Ca {coef[2]:g}"
        + (f" (with growth {coef[1]:g}, {coef[3]:g})" if grown else "")
        + (f"; {sum(m.filled for m in out)} members filled with water" if filled else "")
    )
    return out, settings, notes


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
    # the columns by the header's names: files of OpenFAST 3.5 on have no PitchAxis
    start = next(i for i, line in enumerate(lines) if "DISTRIBUTED BLADE PROPERTIES" in line)
    header = lines[start + 1].split()
    col = header.index("BMassDen") if "BMassDen" in header else 3
    r = hub_r + table[:, 0] * (tip_r - hub_r)
    m = table[:, col] * adjust
    c = math.cos(math.radians(precone))
    mass = float(np.trapezoid(m, r))
    first = float(np.trapezoid(m * r, r))
    second = float(np.trapezoid(m * (r * c) ** 2, r))
    return mass, first, second


def from_openfast(path: str | Path, model=None):
    """The turbine of an OpenFAST model (module doc): on a monopile (SubDyn) or
    floating (MoorDyn, HydroDyn's potential flow, no SubDyn); ``model`` gives what
    OpenFAST does not (the position in the case, the wave loads, damping, time)."""
    path = Path(path).expanduser()
    notes: list[str] = []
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
        aero = find("AeroFile") if keys.get("CompAero", "2") == "2" else None
        servo = find("ServoFile")
        hydro = find("HydroFile")
        moor = find("MooringFile") if keys.get("CompMooring", "0") != "0" else None
        if ed is None:
            raise ImportError_(f"{path.name}: ElastoDyn's file {keys['EDFile']} not found")
        source = path.name
    else:
        ed, sub, sea, aero, servo, source = path, None, None, None, None, path.name
        hydro = moor = None
    ed_lines = _lines(ed)
    e = _keys(ed_lines)
    ed_dir = ed.parent
    floating = sub is None and (moor is not None or _num(e, "PtfmMass", 0.0) > 0)
    jacket = sub is not None and _is_jacket(sub)
    model = _start(Jacket if jacket else Floating if floating else Monopile, model)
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
    if floating:
        lowest = None
    elif jacket:
        frame, got, jnotes = _subdyn_jacket(sub, hydro)
        model.frame, model.frame_n, model.fill_rho = frame, max(1, got["ndiv"]), got["fill_rho"]
        model.superelement = got["modes"]
        model.steel = steel = Steel(*got["steel"])
        model.tp_mass = _num(e, "PtfmMass", 0.0) + got["cmass"]
        model.tp_z = _num(e, "PtfmCMzt", model.tp_z)
        model.tp_Ixx, model.tp_Iyy, model.tp_Izz = (
            _num(e, k, 1.0) for k in ("PtfmRIner", "PtfmPIner", "PtfmYIner")
        )
        lowest = min(min(m.p1[2], m.p2[2]) for m in frame)
        L = model.loads
        L.end_pressure, L.wet_to_swl, conv = _hydrodyn_conventions(hydro, sea)
        L.soil_buoyancy = False
        jnotes = jnotes + ["members reaching into the seabed without buoyancy, as HydroDyn" + conv]
        notes += jnotes
        notes.append(
            f"transition piece {model.tp_mass / 1000:g} t at z = {model.tp_z:g} m "
            "(ElastoDyn's platform"
            + (", SubDyn's masses on the interface joints" if got["cmass"] else "")
            + "); "
            + (
                f"the jacket as a superelement of SubDyn's {got['modes']} Craig-Bampton modes"
                if got["modes"] > 0
                else "the jacket as frame members (SubDyn: Guyan only)"
            )
        )
    elif sub is not None:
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
    if "WtrDpth" in keys and keys["WtrDpth"].lower() != "default":  # the .fst (OpenFAST 4)
        depth = float(keys["WtrDpth"])
    if depth is None and sea is not None:
        sk = _keys(_lines(sea))
        if "WtrDpth" in sk and sk["WtrDpth"].lower() != "default":
            depth = float(sk["WtrDpth"])
    if depth is None and lowest is not None:
        depth = -lowest
    if depth is not None:
        model.water_depth = depth
    else:
        notes.append("no water depth in the files: kept as it was")
    # ---- the RNA: nacelle, hub and blades; the rotor's aerodynamics and controller
    mode = model.rotor.mode
    model.rotor, rna_note = _rotor(e, ed_dir)
    model.rna = model.rotor.lumped()
    notes.append(rna_note)
    if aero is not None:
        diameters, note = _aerodyn(aero, model.rotor)
        notes.append(note)
        if len(diameters) >= 2:
            zs, ds = np.array(diameters).T
            for station in model.tower:
                station.D = float(np.interp(station.z, zs, ds))
    if servo is not None and model.rotor.modelled:
        notes.append(_controller(servo, model.rotor))
    model.rotor.mode = mode if model.rotor.modelled else "parked"
    if floating:
        notes += _platform(model, e, hydro, moor)
        model.rotor.floating = True
        if depth is None and model.moorings.lines:
            model.water_depth = max(-ln.az for ln in model.moorings.lines)
            notes = [n for n in notes if not n.startswith("no water depth")]
            notes.append(f"water depth {model.water_depth:g} m: the anchors' depth")
    model.source = f"OpenFAST: {source}"
    return model, notes


def _start(kind, model):
    """The model an import fills: a copy of the one given when it is of the kind,
    else the kind's own with the given one's place, waves and time."""
    if isinstance(model, kind):
        return model.copy()
    new = kind()
    if model is not None:
        for name in ("x", "y", "swl", "waves", "end"):
            if hasattr(model, name):
                setattr(new, name, getattr(model, name))
    return new


def _matrix(lines: list[str], key: str) -> list[list[float]]:
    """HydroDyn's 6 x 6 matrix whose first row carries ``key``."""
    for i, line in enumerate(lines):
        words = line.split()
        if key in words:
            rows = []
            for row in lines[i : i + 6]:
                numbers = []
                for w in row.split():
                    try:
                        numbers.append(float(w))
                    except ValueError:
                        break
                rows.append((numbers + [0.0] * 6)[:6])
            return rows
    return [[0.0] * 6 for _ in range(6)]


def _platform(
    model: Floating, e: dict[str, str], hydro: Path | None, moor: Path | None
) -> list[str]:
    """ElastoDyn's platform, HydroDyn's potential flow and drag, MoorDyn's lines."""
    notes = []
    h = model.hull
    h.mass = _num(e, "PtfmMass", 0.0)
    h.cog_z = _num(e, "PtfmCMzt", 0.0)
    h.Ixx, h.Iyy, h.Izz = (_num(e, k, 0.0) for k in ("PtfmRIner", "PtfmPIner", "PtfmYIner"))
    if hydro is not None:
        lines = _lines(hydro)
        k = _keys(lines)
        root = k.get("PotFile", "")
        if root and k.get("PotMod", "1") == "1":
            h.database = "wamit"
            h.path = str((hydro.parent / root).resolve())
            h.ulen = _num(k, "WAMITULEN", 1.0)
            h.volume = _num(k, "PtfmVol0", 0.0)
            missing = [
                p for p in (h.path + ext for ext in WAMIT_EXTENSIONS) if not Path(p).is_file()
            ]
            if missing:
                notes.append(f"WAMIT: {len(missing)} of {Path(root).name}.1, .3, .hst not found")
        quad = _matrix(lines, "AddBQuad")
        lin = _matrix(lines, "AddBLin")
        h.drag = [quad[i][i] for i in range(6)]
        h.damping = [lin[i][i] for i in range(6)]
        off = sum(abs(quad[i][j]) for i in range(6) for j in range(6) if i != j)
        notes.append(
            f"platform {h.mass / 1000:,.0f} t from {hydro.name}'s WAMIT files"
            + (" (AddBQuad's off-diagonal terms left out)" if off else "")
        )
    if moor is not None:
        notes += _moordyn(moor, model)
    return notes


def _moordyn(path: Path, model: Floating) -> list[str]:
    """MoorDyn's lines from fixed points (anchors) to the platform (fairleads)."""
    lines = _lines(path)
    sections: dict[str, list[list[str]]] = {}
    headers: dict[str, list[str]] = {}
    current = ""
    skip = 0
    for line in lines:
        upper = line.upper()
        if line.startswith("---") or line.startswith("==="):
            current = (
                "types"
                if "LINE TYPES" in upper or "LINE DICTIONARY" in upper
                else "points"
                if "POINTS" in upper or "CONNECTION" in upper or "NODE PROPERTIES" in upper
                else "lines"
                if "LINES" in upper or "LINE PROPERTIES" in upper
                else ""
            )
            skip = 2
            continue
        if not current:
            continue
        if skip == 2:
            headers[current] = [w.lower() for w in line.split()]
        if skip:
            skip -= 1
            continue
        if line.split():
            sections.setdefault(current, []).append(line.split())

    def col(kind, names, row, default=None):
        head = headers.get(kind, [])
        for name in names:
            if name in head and head.index(name) < len(row):
                return row[head.index(name)]
        return default

    types = {}
    for row in sections.get("types", []):
        types[row[0]] = LineType(
            d=float(col("types", ["diam", "d"], row, 0)),
            mass=float(col("types", ["massden", "massdeninair", "mass"], row, 0)),
            EA=float(col("types", ["ea"], row, 0)),
            BA=float(col("types", ["ba/-zeta", "ba"], row, -1)),
            Cdn=float(col("types", ["cd", "cdn"], row, 1.2)),
            Can=float(col("types", ["ca", "can"], row, 1.0)),
            Cdt=float(col("types", ["cdax", "cdt"], row, 0.05)),
            Cat=float(col("types", ["caax", "cat"], row, 0.0)),
        )
    points = {}
    for row in sections.get("points", []):
        kind = col("points", ["type", "attachment"], row, "").lower()
        xyz = [float(col("points", [a], row, 0)) for a in ("x", "y", "z")]
        points[row[0]] = (kind, xyz)
    out, notes, used, nseg = [], [], [], 20
    for row in sections.get("lines", []):
        a = col("lines", ["attacha", "nodeanch"], row)
        b = col("lines", ["attachb", "nodefair"], row)
        L = float(col("lines", ["unstrlen"], row, 0))
        if a not in points or b not in points:
            continue
        ends = {points[a][0]: points[a][1], points[b][0]: points[b][1]}
        anchor = ends.get("fixed") or ends.get("anchor")
        fair = ends.get("vessel") or ends.get("body1") or ends.get("coupled")
        if anchor is None or fair is None:
            notes.append(f"MoorDyn line {row[0]}: not from the seabed to the platform, left out")
            continue
        out.append(Line(*anchor, *fair, L))
        used.append(col("lines", ["linetype"], row, ""))
        nseg = int(float(col("lines", ["numsegs"], row, nseg)))
    m = model.moorings
    m.lines = out
    if used and used[0] in types:
        m.type = types[used[0]]
    if len(set(used)) > 1:
        notes.append("MoorDyn's lines are of several types: all take the first one's")
    m.nseg = nseg
    k = _keys(lines)
    m.kb, m.cb = _num(k, "kbot", m.kb), _num(k, "cbot", m.cb)
    notes.insert(0, f"{len(out)} mooring lines from {path.name}")
    return notes


def _rotor(e: dict[str, str], folder: Path) -> tuple[Rotor, str]:
    """ElastoDyn's nacelle (with the yaw bearing), hub and blades."""
    r = Rotor(
        overhang=_num(e, "OverHang", 0.0),
        shaft_height=_num(e, "Twr2Shft", 0.0),
        tilt=_num(e, "ShftTilt", 0.0),
        precone=_num(e, "PreCone(1)", 0.0),
        hub_cm=_num(e, "HubCM", 0.0),
        R_hub=_num(e, "HubRad", 0.0),
        R_tip=_num(e, "TipRad", 0.0),
        blades=int(_num(e, "NumBl", 3)),
        hub_mass=_num(e, "HubMass", 0.0),
        hub_inertia=_num(e, "HubIner", 0.0),
        gen_inertia=_num(e, "GenIner", 0.0),
        gearbox=_num(e, "GBRatio", 1.0),
    )
    nac, yaw = _num(e, "NacMass", 0.0), _num(e, "YawBrMass", 0.0)
    nx, ny, nz = _num(e, "NacCMxn", 0.0), _num(e, "NacCMyn", 0.0), _num(e, "NacCMzn", 0.0)
    own = max(_num(e, "NacYIner", 0.0) - nac * (nx**2 + ny**2), 0.0)
    mass = nac + yaw
    if mass > 0:  # the yaw bearing at the tower's top, with the nacelle
        cx, cz = nac * nx / mass, nac * nz / mass
        r.nacelle_mass, r.nacelle_dx, r.nacelle_dz = mass, cx, cz
        r.nacelle_I = own + nac * ((nx - cx) ** 2 + (nz - cz) ** 2) + yaw * (cx**2 + cz**2)
    blade_note = "no blade file"
    blade_file = (folder / e.get("BldFile1", e.get("BldFile(1)", ""))).resolve()
    if blade_file.is_file():
        r.blade_mass, r.blade_first, r.blade_second = _blade_mass(
            blade_file, r.R_hub, r.R_tip, r.precone
        )
        r.structure = str(blade_file)
        blade_note = f"{r.blades} blades of {r.blade_mass / 1000:.1f} t ({blade_file.name})"
    lumped = r.lumped()
    if lumped.mass <= 0:
        return r, "ElastoDyn gives no RNA mass"
    note = (
        f"RNA {lumped.mass / 1000:.1f} t (nacelle {nac / 1000:.1f} t, yaw bearing "
        f"{yaw / 1000:.1f} t, hub {r.hub_mass / 1000:.1f} t, {blade_note}), centre of mass "
        f"{lumped.dx:.2f} m downwind and {lumped.dz:.2f} m above the tower top"
    )
    return r, note


def _aerodyn(path: Path, rotor: Rotor) -> tuple[list[tuple[float, float]], str]:
    """AeroDyn's blade file and polars into the rotor; the tower's diameters
    (height, D) for its shadow and the drawing."""
    lines = _lines(path)
    keys = _keys(lines)
    folder = path.parent
    blade = keys.get("ADBlFile(1)", "")
    if blade:
        rotor.blade = str((folder / blade).resolve())
    rotor.airfoils = []
    for i, line in enumerate(lines):
        words = line.split()
        if len(words) >= 2 and words[1] == "NumAFfiles":
            n = int(float(words[0]))
            for k in range(n):
                name = lines[i + 1 + k].split()[0].strip('"')
                rotor.airfoils.append(str((folder / name).resolve()))
            break
    missing = [f for f in [rotor.blade, *rotor.airfoils] if not f or not Path(f).is_file()]
    if missing:
        rotor.blade, rotor.airfoils = "", []
        return [], f"AeroDyn: {len(missing)} of its files not found: the rotor stays lumped"
    tower = _table(lines, "TwrElev", 1)
    diameters = [(float(z), float(d)) for z, d in tower[:, :2]] if tower.shape[1] >= 2 else []
    # the wind's drag on the tower: AeroDyn's TwrAero and its TwrCd (their mean)
    twr_aero = keys.get("TwrAero", "true").strip('"').lower() in ("true", "t")
    if not twr_aero:
        rotor.tower_cd = 0.0
    elif tower.shape[0] and tower.shape[1] >= 3:
        rotor.tower_cd = round(float(np.mean(tower[:, 2])), 4)
    drag = (
        f", tower drag Cd {rotor.tower_cd:g}"
        if rotor.tower_cd > 0
        else ", no tower drag (TwrAero False)"
    )
    return (
        diameters,
        f"rotor from {path.name}: {len(rotor.airfoils)} polars{drag}{_bem(keys, rotor)}",
    )


def _bem(keys: dict[str, str], rotor: Rotor) -> str:
    """AeroDyn's blade element momentum options into the rotor; the note's part ("" when
    all are CORAL's defaults)."""

    def flag(name: str) -> bool | None:
        value = keys.get(name, "").strip('"').lower()
        return True if value in ("true", "t") else False if value in ("false", "f") else None

    def number(name: str) -> int | None:
        try:
            return int(float(keys[name]))
        except (KeyError, ValueError):
            return None

    # AeroDyn 4 (OpenFAST v4): BEM_Mod 1 legacy, 2 polar projection (the skew correction
    # times F); Skew_Mod -1, 0: no skew correction, 1 Pitt-Peters. AeroDyn 15 (v3): no
    # BEM_Mod, the legacy one; SkewMod 1 uncoupled (none), 2 Pitt-Peters
    bem = number("BEM_Mod")
    rotor.skew_loss = bem != 1 if bem is not None else "SkewMod" not in keys
    skew = number("Skew_Mod")
    if skew is not None:
        rotor.skew = skew == 1
    elif number("SkewMod") is not None:
        rotor.skew = number("SkewMod") != 1
    ai, ti = flag("AIDrag"), flag("TIDrag")
    if ai is not None or ti is not None:
        # CORAL has one switch for both: with AeroDyn's axial drag (the larger effect)
        rotor.drag_induction = ai if ai is not None else bool(ti)
    for name, attr in (("TipLoss", "tip_loss"), ("HubLoss", "hub_loss"), ("TanInd", "tangential")):
        value = flag(name)
        if value is not None:
            setattr(rotor, attr, value)
    parts = rotor.bem_flags().split()
    if bem is not None:
        parts.insert(0, f"BEM_Mod {bem}")
    return ", " + " ".join(parts) if parts else ""


def _controller(servo: Path, rotor: Rotor) -> str:
    """The rated power and speed and the torque law of ServoDyn's DISCON (ROSCO)."""
    keys = _keys(_lines(servo))
    discon = keys.get("DLL_InFile", "")
    path = (servo.parent / discon).resolve() if discon else None
    if path is None or not path.is_file():
        return "no DISCON file: the controller's rated power and speed are to be given"
    found, tables = {}, {}
    for line in _lines(path):
        values, _, comment = line.partition("!")
        words, names = values.split(), comment.split()
        if not words or not names:
            continue
        try:
            numbers = [float(w) for w in words]
        except ValueError:
            continue
        found[names[0]] = numbers[0]
        tables[names[0]] = numbers
    speed, power = found.get("PC_RefSpd"), found.get("VS_RtPwr")
    if not speed or not power:
        return f"{path.name}: no PC_RefSpd or VS_RtPwr"
    gearbox = rotor.gearbox or 1.0
    omega = speed / gearbox  # the rotor's rad/s
    rotor.rpm_rated = round(omega * 60 / (2 * math.pi), 4)
    rotor.P_rated = power
    efficiency = found.get("VS_GenEff", 100.0) / 100.0
    rotor.efficiency = efficiency if 0 < efficiency <= 1 else 1.0
    # CORAL's torque law reaches the rated power at the rated speed only if K omega^3
    # stays below it: a tip-speed limited rotor (IEA 15, 22 MW) takes 0.82 P/omega^3
    limit = 0.82 * power / rotor.efficiency / (speed**3)
    K = found.get("VS_Rgn2K", 0.0)
    rotor.K = K if 0 < K <= limit else round(limit, -3)
    note = (
        f"controller from {path.name}: {power / 1e6:g} MW (electrical, efficiency "
        f"{rotor.efficiency:.3g}) at {rotor.rpm_rated:g} rpm, "
        f"K {rotor.K:.4g} N m s²"
    )
    kp, ki = tables.get("PC_GS_KP"), tables.get("PC_GS_KI")
    if kp and ki:  # ROSCO's gains at its first scheduled pitch, without a schedule
        rotor.KP, rotor.KI, rotor.theta_K = abs(kp[0]) * gearbox, abs(ki[0]) * gearbox, 1000.0
        note += f", pitch gains KP {rotor.KP:.3g} s, KI {rotor.KI:.3g} (ROSCO's first, no schedule)"
    if K > limit:
        note += f" (DISCON's {K:.4g} reaches the rated power below the rated speed)"
    return note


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


def import_turbine(path: str | Path, model=None):
    """A model from files: a turbine from OpenFAST (.fst, .dat: on a monopile, a
    jacket or floating) or windIO (.yaml, .yml), boats from the Schilksee tables (hulls.csv,
    berths.csv)."""
    from lagoonviz.core.coral.boats import from_berths

    suffix = Path(path).suffix.lower()
    if suffix in (".yaml", ".yml"):
        return from_windio(path, model if isinstance(model, Monopile) else None)
    if suffix == ".csv":
        return from_berths(path, model if model is not None and model.kind == "boats" else None)
    return from_openfast(path, model)
