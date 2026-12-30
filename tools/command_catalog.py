# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The commands of ctrl.txt (REEF3D) and control.txt (DIVEMesh), read from the user
guides, for LAGOON's set-up editor:

    python tools/command_catalog.py ~/Codelite/UserGuides \
        --reef3d ~/Codelite/REEF3D --divemesh ~/Codelite/DIVEMesh

writes ``src/lagoonviz/core/data/catalog/reef3d.json`` and ``divemesh.json``. Each
command of the guides' reference chapters, e.g. ``\\item[P 51 *] {\\color{blue}
{double}} $x$, {\\color{blue} {double}} $y$ Wave gauge \\\\ ...`` with its
``description`` list of options and its default, becomes::

    "P 51": {"title": "Wave gauge", "repeat": true,
             "params": [{"name": "x", "type": "double"}, {"name": "y", "type": "double"}],
             "options": {}, "default": [], "text": "...", "modules": "SFNC"}

How many values a command takes, and whether it may be repeated, comes from the
programs' own readers (``src/read_control.cpp`` of REEF3D and DIVEMesh) when their
source trees are given: they are what counts. Commands the readers know and the
guides do not describe yet are added, described by the comment of their default in
the program's ``src/ini.cpp`` (``Q68=1;  // int bedload layer: bed shear stress, ...``)
where it has one.

Run it again when the guides or the readers change; ``tests/core/test_controlfile.py``
checks the files. Without the guides (``--update``), the catalogue as it is takes the
readers' new commands:

    python tools/command_catalog.py --update --reef3d ~/Codelite/REEF3D
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "lagoonviz" / "core" / "data" / "catalog"

GUIDES = {
    "reef3d": (
        "REEF3D_User_Guide/REEF3D-UserGuide.tex",
        r"\section{A :: Hydrodynamic models}",
        r"\chapter{Compiling the Code}",
        "REEF3D",
        "ctrl.txt",
    ),
    "divemesh": (
        "DIVEMesh_User_Guide/DIVEMesh-UserGuide.tex",
        r"\chapter{The",
        r"\end{document}",
        "DIVEMesh",
        "control.txt",
    ),
}

#: LaTeX symbols in parameter names and descriptions, as text
SYMBOLS = {
    r"\Delta": "Δ",
    r"\delta": "δ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\Gamma": "Γ",
    r"\epsilon": "ε",
    r"\varepsilon": "ε",
    r"\eta": "η",
    r"\theta": "θ",
    r"\Theta": "Θ",
    r"\kappa": "κ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\xi": "ξ",
    r"\pi": "π",
    r"\rho": "ρ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\phi": "φ",
    r"\varphi": "φ",
    r"\psi": "ψ",
    r"\omega": "ω",
    r"\Omega": "Ω",
    r"\chi": "χ",
    r"\zeta": "ζ",
    r"\partial": "∂",
    r"\infty": "∞",
    r"\geq": "≥",
    r"\leq": "≤",
    r"\ge": "≥",
    r"\le": "≤",
    r"\neq": "≠",
    r"\approx": "≈",
    r"\times": "×",
    r"\cdot": "·",
    r"\pm": "±",
    r"\circ": "°",
    r"\degree": "°",
    r"\rightarrow": "→",
    r"\to": "→",
    r"\sim": "~",
    r"\ldots": "…",
    r"\dots": "…",
    r"\cdots": "…",
    r"\quad": " ",
    r"\qquad": " ",
    r"\,": " ",
    r"\;": " ",
    r"\!": "",
    r"\%": "%",
    r"\&": "&",
    r"\_": "_",
    r"\#": "#",
    r"\$": "$",
    r"\{": "{",
    r"\}": "}",
    r"\\": " ",
    "~": " ",
    "--": "–",
}

_ITEM = re.compile(r"\\item\s*\[\s*([A-Z])\s+(\d+)\s*(\$?\s*\*\s*\$?)?\s*\]")
_TYPE = re.compile(r"\{\\color\{blue\}\s*\{\s*(int|double|char|string|text)\s*\}\s*\}")
_VALID = re.compile(r"\\item\s*\[\s*((?:\\(?:yes|no)\s*(?:\\quad)?\s*){4})\]")
_OPTION = re.compile(r"\\item\s*\[([^\]]*)\]\s*(.*)")


def plain(text: str) -> str:
    """LaTeX of a description as plain text: commands and math markup out."""
    text = re.sub(r"(?<!\\)%.*", "", text)  # comments
    text = re.sub(r"\\(?:citep?|citet|ref|eqref|label|cite)\{[^}]*\}", "", text)
    text = re.sub(r"\\(?:vspace|hspace|needspace)\*?\{[^}]*\}", "", text)
    text = re.sub(
        r"\\(?:mathrm|texttt|textbf|textit|text|emph|mathbf|mathit|bf|it|tt)(?![a-zA-Z])\s*",
        "",
        text,
    )
    text = re.sub(r"\\(?:frac)\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\(?:sqrt)\{([^{}]*)\}", r"√(\1)", text)
    text = re.sub(r"\\(?:left|right|big|Big)\s*", "", text)
    text = re.sub(r"\\(?:overline|bar|hat|tilde|vec)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\{\\color\{[a-z]+\}\s*\{([^{}]*)\}\s*\}", r"\1", text)
    text = re.sub(r"\\color\{[a-z]+\}", "", text)
    for symbol in sorted(SYMBOLS, key=len, reverse=True):
        if symbol.startswith("\\") and symbol[1:].isalpha():
            text = re.sub(re.escape(symbol) + r"(?![a-zA-Z])", SYMBOLS[symbol], text)
        else:
            text = text.replace(symbol, SYMBOLS[symbol])
    text = re.sub(r"_\{([^{}]*)\}", r"_\1", text)
    text = re.sub(r"\^\{([^{}]*)\}", r"^\1", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", "", text)  # anything else
    text = text.replace("$", "").replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", text).strip()


def _symbol(name: str) -> bool:
    """Whether the first word of a value is a symbol that names it (``$H_s$``, ``N1``,
    ``x_start``, ``Q``, ``ID``) rather than the first word of a title or of a name
    in words (``Ice``, ``wave``)."""
    if name.startswith("$"):
        return True
    if any(c.isdigit() for c in name) or "_" in name:
        return True
    return len(name) <= 2 or (len(name) <= 3 and name.isupper())


def _params(head: str) -> tuple[list[dict], str]:
    """The values and the title of a command head: ``{int} N1, {double} x1 Title``
    (REEF3D, a type before each value) or ``{double} title; $x_{start}, x_{end}$``
    (DIVEMesh, one type, names after the semicolon)."""
    types = list(_TYPE.finditer(head))
    if not types:
        return [], plain(head)
    if ";" in head[types[-1].end() :] and len(types) == 1:
        kind = types[0].group(1)
        before, after = head[types[0].end() :].split(";", 1)
        names = [plain(n) for n in re.split(r",(?![^{]*\})", after) if plain(n)]
        # "each of the 4 points is given by ..." has no short names: the title says it
        if not names or any(len(n) > 24 for n in names):
            return [{"name": "", "type": kind, "count": 0}], plain(before + ";" + after)
        return [{"name": n, "type": kind} for n in names], plain(before)
    params = []
    title = ""
    for index, match in enumerate(types):
        end = types[index + 1].start() if index + 1 < len(types) else len(head)
        rest = head[match.end() : end]
        if index + 1 < len(types):
            # the value's name, up to its comma; text before the next type belongs to it
            params.append({"name": plain(rest.rstrip().rstrip(",")), "type": match.group(1)})
            continue
        # last value: its name is the first math or word group, the rest is the title
        rest = rest.strip()
        group = re.match(r"((?:\$[^$]*\$\s*,?\s*)+)(.*)", rest, re.S)
        if group and len(types) == 1 and "," in group.group(1):
            # one type for a list of values: ``{double} $x_1, y_1, z_1$, $x_2, ...$``
            names = [plain(n) for n in group.group(1).replace("$", "").split(",") if plain(n)]
            params.extend({"name": n, "type": match.group(1)} for n in names)
            title = group.group(2)
            break
        name_match = re.match(r"(\$[^$]*\$|[^\s,]+)(\s*,)?\s*(.*)", rest, re.S)
        if name_match is None:
            params.append({"name": "", "type": match.group(1)})
            break
        name, comma, title = name_match.group(1), name_match.group(2), name_match.group(3)
        kind = match.group(1)
        listed = [plain(n) for n in rest.split(",")]
        if len(types) == 1 and len(listed) > 1 and all(0 < len(n) <= 6 for n in listed):
            # one type for a short list: ``{double} $\\Delta$x, $\\Delta$y, $\\Delta$z``
            params.extend({"name": n, "type": match.group(1)} for n in listed)
            title = ""
            break
        if len(types) == 1:
            # one value: ``{int} N1 Number of ...`` names it (a symbol, then a title
            # with a capital); ``{int} Ice floes``, ``{double} $t/T$ before ...``,
            # ``{double} KC number for ...`` are titles that start with a word or a
            # symbol, the value unnamed
            if not title.strip() and not name.startswith("$"):
                params.append({"name": "", "type": kind})  # ``{int} DEM``: a title
                title = name
            elif _symbol(name) and (comma or plain(title)[:1].isupper()):
                params.append({"name": plain(name), "type": kind})
            else:
                params.append({"name": "", "type": kind})
                title = rest
            break
        # the last of several values: a symbol names it (``{double} Q patchBC
        # discharge``); words name it up to the title's first capital (``{double}
        # wave height, {double} wave period``: no title, the names say it)
        if _symbol(name):
            params.append({"name": plain(name), "type": kind})
            break
        words = rest.split()
        capital = next((i for i, w in enumerate(words) if i and w[:1].isupper()), None)
        if capital is not None:
            name, title = " ".join(words[:capital]), " ".join(words[capital:])
        elif len(words) <= 3:
            name, title = rest, ""
        params.append({"name": plain(name), "type": kind})
    return params, plain(title)


def _default_values(text: str) -> list[str]:
    """The default values, if the text is only numbers: ``0.0 ; 0.0`` or ``[4x] 0.0 ;
    0.0 ; 0.0`` (each repeated); else none (``na``, ``not set``, words)."""
    repeat = 1
    found = re.match(r"\[(\d+)\s*x\]\s*(.*)", text)
    if found:
        repeat, text = int(found.group(1)), found.group(2)
    tokens = [t for t in re.split(r"[;\s]+", text) if t]
    try:
        for token in tokens:
            float(token)
    except ValueError:
        return []
    return tokens * repeat


def _count(params: list[dict], default: list[str]) -> int | None:
    """How many values the command takes (None: not known, e.g. one type, no names
    and no default)."""
    if len(params) == 1 and not params[0]["name"]:
        if params[0].get("count") == 0 and not default:
            return None
        return max(1, len(default))
    return len(params) or None


def _split_items(body: str) -> list[tuple[int, re.Match]]:
    return [(m.start(), m) for m in _ITEM.finditer(body)]


def parse(text: str, start: str, end: str) -> dict:
    """The commands between the start and end markers of a guide."""
    begin = text.index(start)
    stop = text.find(end, begin)
    body = text[begin : stop if stop > 0 else len(text)]
    sections = {}
    for match in re.finditer(r"\\section\*?\{\s*([A-Z])\s*::\s*([^}]*)\}", body):
        sections[match.group(1)] = plain(match.group(2))
    commands: dict[str, dict] = {}
    items = _split_items(body)
    for index, (position, match) in enumerate(items):
        after = body[match.end() : items[index + 1][0] if index + 1 < len(items) else len(body)]
        if not _TYPE.match(after.lstrip()) and not after.lstrip().startswith("input for"):
            # "input for the three zones of B 101 8: {int} N1, ..." (DIVEMesh) is a
            # command too; any other item (a cross reference) is not
            if not _TYPE.search(after.split("\n", 1)[0]):
                continue
        code = f"{match.group(1)} {int(match.group(2))}"
        if code in commands:
            continue  # the first definition counts
        # the head: up to "\\" or the end of the line
        line_end = after.find("\n")
        head = after if line_end < 0 else after[:line_end]
        long = "" if line_end < 0 else after[line_end:]
        if "\\\\" in head:
            head, extra = head.split("\\\\", 1)
            long = extra + long
        # options and default in the description list that follows
        options: dict[str, str] = {}
        default: list[str] = []
        default_text = ""
        description = re.search(r"\\begin\{description\}(.*?)\\end\{description\}", long, re.S)
        text_part = long[: description.start()] if description else long
        if description:
            for option in _OPTION.finditer(description.group(1)):
                key, label = option.group(1).strip(), plain(option.group(2))
                if key.startswith("default"):
                    default_text = plain(label)
                    default = _default_values(default_text)
                elif key and not key.startswith("\\"):
                    options[plain(key)] = label
        # validity marks (REEF3D): the \yes/\no item just before this one
        valid = ""
        before = body[max(0, position - 400) : position]
        marks = list(_VALID.finditer(before))
        if marks:
            flags = re.findall(r"\\(yes|no)", marks[-1].group(1))
            valid = "".join(c for c, f in zip("SFNC", flags, strict=False) if f == "yes")
        head_text = head
        prefix = ""
        if not _TYPE.match(head.lstrip()):  # "input for the three zones of B 101 8: ..."
            first = _TYPE.search(head)
            prefix = plain(head[: first.start()]).rstrip(":") if first else ""
            head_text = head[first.start() :] if first else head
        params, title = _params(head_text)
        if prefix:
            title = prefix + (f"; {title}" if title else "")
        if not title:  # only the values are named (A 371: U_10, direction)
            title = ", ".join(p["name"] for p in params if p["name"])
        entry = {
            "title": title,
            "repeat": bool(match.group(3)),
            "params": params,
            "values": _count(params, default),
            "options": options,
            "default": default,
            "text": plain(text_part)[:1200],
        }
        if default_text and not default:
            entry["default_text"] = default_text
        if valid:
            entry["modules"] = valid
        commands[code] = entry
    return {"sections": sections, "commands": commands}


def read_source(path: Path) -> dict[str, dict]:
    """The commands a program's reader (``read_control.cpp``) knows: code -> how many
    values it reads and whether it may be repeated (read in the second pass into
    arrays, one per line)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"//[^\n]*", "", text)
    passes = [m.start() for m in re.finditer(r"while\s*\(\s*!\s*control\.eof\(\)\s*\)", text)]
    # the code each "case N:" belongs to: the letter of the "case 'X':" before it
    # (``case 'S': case 'O':`` read the same commands: the first letter counts)
    marks = []
    # (a pass ends where the file is closed: what follows is not its last command's)
    ends = [m.start() for m in re.finditer(r"control\s*\.\s*close\s*\(", text)] + [len(text)]
    for match in re.finditer(r"case\s+'([A-Z])'\s*:|case\s+(\d+)\s*:", text):
        marks.append((match.start(), match.end(), match.group(1), match.group(2)))
    found: dict[str, dict] = {}
    letter = ""
    fresh = False  # a letter with no command yet: a following letter is an alias
    for index, (start, end, char, number) in enumerate(marks):
        if char:
            if not (fresh and letter):
                letter = char
            fresh = True
            continue
        fresh = False
        if not letter:
            continue
        stop = marks[index + 1][0] if index + 1 < len(marks) else len(text)
        stop = min(stop, next(e for e in ends if e >= end))
        body = text[end:stop]
        reads = 0
        for statement in re.finditer(r"((?:for\s*\([^)]*\)\s*)?)control\s*>>([^;]*);", body):
            names = [n.strip() for n in statement.group(2).split(">>")]
            if names == ["test"] or names[0] == "test":
                continue  # a look ahead (B 96), not a value
            loop = re.search(r"<\s*(\d+)", statement.group(1) or "")
            reads += len(names) * (int(loop.group(1)) if loop else 1)
        code = f"{letter} {int(number)}"
        second = len(passes) >= 2 and start > passes[1]
        entry = found.setdefault(code, {"values": 0, "repeat": False})
        entry["values"] = max(entry["values"], reads)
        entry["repeat"] = entry["repeat"] or second
    return found


#: commands the guides do not describe yet, as REEF3D's reader and vrans_ini.cpp
#: take them: (title, parameter names, modules, text)
_MATERIAL = ["n", "d_50", "α", "β"]
_VRANS = (
    "Porosity n, mean grain diameter d_50 in m and the linear and nonlinear "
    "resistance coefficients α and β follow the coordinates in m."
)
FROM_READER = {
    "A 418": (
        "FNPF, linear runs: the shore reflects by its slope",
        ["H_s", "T_p"],
        "F",
        "Linear FNPF runs (A 314 1) with a coast band (A 341, A 342): significant wave height [m] "
        "and peak period [s] of the sea for which the shore sends a part of the waves back, by "
        "the slope of the bed (Battjes). 0: the shore absorbs them.",
    ),
    "B 270": (
        "VRANS porous box",
        ["x_start", "x_end", "y_start", "y_end", "z_start", "z_end", *_MATERIAL],
        "C",
        _VRANS,
    ),
    "B 274": (
        "VRANS porous vertical cylinder",
        ["x_center", "y_center", "z_start", "z_end", "radius", *_MATERIAL],
        "C",
        _VRANS,
    ),
    "B 281": (
        "VRANS porous wedge in x-direction",
        ["x_start", "x_end", "y_start", "y_end", "z_start", "z_end", *_MATERIAL],
        "C",
        "The top runs from z_start at x_start to z_end at x_end, the base at the lower. " + _VRANS,
    ),
    "B 282": (
        "VRANS porous wedge in y-direction",
        ["x_start", "x_end", "y_start", "y_end", "z_start", "z_end", *_MATERIAL],
        "C",
        "The top runs from z_start at y_start to z_end at y_end, the base at the lower. " + _VRANS,
    ),
    "B 291": (
        "VRANS porous plate in x-direction",
        ["x_start", "x_end", "y_start", "y_end", "z_start", "z_end", "d", *_MATERIAL],
        "C",
        "A band of thickness d in m above the line from z_start at x_start to z_end at "
        "x_end. " + _VRANS,
    ),
}


def _newer(title: str, text: str, modules: str, options=None, unit_type="int", default="0"):
    """An entry of one value the user guide does not have yet."""
    return {
        "title": title,
        "repeat": False,
        "params": [{"name": "", "type": unit_type}],
        "values": 1,
        "options": options or {},
        "default": [default],
        "text": text + " Not in the user guide yet.",
        "modules": modules,
        "documented": False,
    }


#: what changed since the user guide: code -> (default, sentence added to its text)
CHANGED = {
    "A 231": (
        "-1",
        "Default since December 2026: -1, on (1) in the semi-implicit scheme with the "
        "hydrostatic pressure (A 220 0), off with the non-hydrostatic one.",
    ),
    "A 232": ("0.005", "Default since December 2026: 0.005 m (0.05 m before)."),
    "A 221": (
        "1",
        "In newer versions option 1 excludes only the cells directly next to a dry cell; option 2 "
        "is option 1, but dry land above the water of a cell deeper than its cell size (a quay, a "
        "breakwater) is a wall there (one Cartesian grid without mesh refinement).",
    ),
}

#: choices newer than the guide the catalogue was made from, as REEF3D's sources have
#: them (a choice given here replaces the guide's words, where its meaning changed)
CHOICES = {
    "A 518": {
        "1": "wall function: the bed shear from A 519",
        "2": "no slip: the flow at the bed resolved",
    },
    "A 210": {
        "11": "semi-implicit, one-step (BCG) predictor",
        "12": "semi-implicit, SSP-RK2 predictor",
        "13": "semi-implicit, SSP-RK3 predictor",
    },
    "A 213": {"3": "TENO5, limited (van Leer) at fronts"},
    "A 221": {
        "0": "exclude cells within two cells of a dry cell and very shallow cells",
        "1": "exclude cells next to a dry cell",
        "2": "as 1, dry land next to deep water acts as a wall",
    },
    "A 310": {"5": "theta-Robin (semi-implicit)"},
    "A 350": {"5": "crest tracking as 4, with deep-water breakers (Derakhti et al. 2018)"},
    "A 352": {"5": "no filter, a minimum viscosity in the depth-induced breaking zone"},
    "A 367": {
        "1": "ON, b(Γ) with A 350 4, b(S) with A 350 5 and A 550 5",
        "2": "ON, b(Γ) with A 350 5 and A 550 5",
    },
    "A 510": {
        "11": "semi-implicit, one-step (BCG) predictor",
        "12": "semi-implicit, SSP-RK2 predictor",
        "13": "semi-implicit, SSP-RK3 predictor",
    },
    "A 527": {"3": "TENO5, limited (van Leer) at fronts"},
    "A 550": {"5": "as 4, with the deep-water breakers of A 350 5"},
    "A 567": {
        "4": "ON, in all layers, T 37 plus the depth below the surface",
        "5": "ON, Naot and Rodi (1982), with the distance to the side walls",
    },
    "A 718": {"3": "from an FNPF transfer function (seastate-transfer.r3k)"},
    "B 77": {
        "3": "CFD, as 1 with the density of the smoothed interface integrated",
        "4": "CFD, as 3 in the water, zero gradient in the interface band and the air",
    },
    "B 85": {"12": "SWAN 2D spectrum file (*.spc)"},
    "B 92": {"0": "no waves"},
    "B 98": {"9": "paddle absorption (NHFLOW with A 510 2 or 3)"},
    "B 99": {"9": "paddle absorption (NHFLOW with A 510 2 or 3)"},
    "D 30": {"2": "as 1", "3": "as 1"},
    "G 40": {"2": "as 1, patches moved to other ranks at every regrid (only for tests)"},
    "N 40": {
        "5": "one-step scheme, Godunov convection, one projection",
        "6": "one-step scheme, Godunov convection, two projections (half and full step)",
        "22": "as 2",
        "23": "as 3",
        "24": "as 4",
    },
    "N 48": {
        "2": "ON, time step from the stability limit of the grid with N 47 (FNPF, else as 1)",
    },
    "X 14": {
        "2": "ON, with the normal at the face, for symmetric bodies",
        "11": "ON, with the added mass of the hull on the grid (one body, N 40 5, no refinement)",
    },
    "X 15": {
        "10": "the body as a solid with cut faces",
        "11": "cell and face fractions of the body, with its added mass on the grid "
        "(floating bodies)",
    },
    "X 50": {"0": "OFF, no VTP or STL files"},
}

#: commands newer than the reader the catalogue was made from, per program: their
#: whole entry
NEWER = {
    "reef3d": {
        "A 237": _newer(
            "Subgrid bathymetry",
            "SFLOW semi-implicit (A 210 11, 12, 13), hydrostatic: the bed inside the cells and "
            "along the faces from subgrid-topo.asc, a raster finer than the grid.",
            "S",
            {"0": "off", "1": "on, from subgrid-topo.asc"},
        ),
        "A 238": _newer(
            "Hydraulic structures",
            "SFLOW semi-implicit (A 210 11, 12, 13), hydrostatic: weirs, dams that breach, gates, "
            "bridges, culverts and pumps from structures.dat.",
            "S",
            {"0": "off", "1": "on, from structures.dat"},
        ),
        "A 239": _newer(
            "Vegetation from a file",
            "SFLOW, NHFLOW: the drag of rigid plants from vegetation.dat: patches with height, "
            "stem diameter, density and drag coefficient.",
            "SN",
            {"0": "off", "1": "on, from vegetation.dat"},
        ),
        "A 245": _newer(
            "Transport of substances",
            "SFLOW: tracers and nutrients, temperature, oxygen, bacteria and mud from "
            "transport.dat.",
            "S",
            {"0": "off", "1": "on, from transport.dat"},
        ),
        "P 17": _newer(
            "NetCDF output",
            "SFLOW, NHFLOW: the fields every so many seconds into one file with CF names, "
            "REEF3D_SFLOW.nc or REEF3D_NHFLOW.nc; 0: off.",
            "SN",
            None,
            "double",
            "0.0",
        ),
        "G 50": {
            "title": "Curvilinear horizontal grid",
            "repeat": False,
            "params": [{"name": "", "type": "int"}],
            "values": 1,
            "options": {
                "0": "Cartesian",
                "1": "multi-block grid (blocks.dat, DIVEMesh R 20 1)",
                "2": "nodes of curvgrid.dat",
            },
            "default": ["0"],
            "text": (
                "Curvilinear horizontal grid for SFLOW and NHFLOW. The DIVEMesh grid is its "
                "logical box (ni x nj cells); curvgrid.dat holds ni nj, then x y zb of every "
                "node, i fastest. With 1, blocks.dat holds the blocks of a multi-block grid "
                "(block 0 the DIVEMesh grid, the blocks 1.. beside it, point matching along "
                "their interfaces). Not in the user guide yet."
            ),
            "modules": "SN",
            "documented": False,
        },
        "G 54": {
            "title": "Open face of a block of a multi-block grid",
            "repeat": True,
            "params": [
                {"name": "b", "type": "int"},
                {"name": "t", "type": "int"},
                {"name": "v", "type": "double"},
            ],
            "values": 3,
            "options": {},
            "default": [],
            "text": (
                "Multi-block grid (G 50 1): block b (1..) gets an open face, t 1: the "
                "discharge v (m3/s) in through its -i face, t 2: the water level v (m) at "
                "its +i face (ramped from F 60 as F 64). One line per face; the face must "
                "have no interface. The in- and outflow of block 0 stay B 60, W 10, F 62. "
                "Not in the user guide yet."
            ),
            "modules": "SN",
            "documented": False,
        },
    },
    "divemesh": {
        "R 20": {
            "title": "Multi-block grid",
            "repeat": False,
            "params": [{"name": "", "type": "int"}],
            "values": 1,
            "options": {"0": "off", "1": "blocks from blocks.dat"},
            "default": ["0"],
            "text": (
                "Multi-block grid from blocks.dat (REEF3D G 50 1): block 0 is the grid of "
                "the run (its ni x nj cells the logical box), the blocks 1.. meet it and "
                "each other along whole edges, node on node. Not in the user guide yet."
            ),
            "modules": "",
            "documented": False,
        },
        "R 21": {
            "title": "Ring cells of block 0 at its interfaces",
            "repeat": False,
            "params": [{"name": "", "type": "int"}],
            "values": 1,
            "options": {},
            "default": ["8"],
            "text": (
                "Multi-block grid (R 20 1): the cells of the neighbour blocks kept around "
                "block 0 on its interface faces; REEF3D needs at least its ghost cells "
                "plus 3. Not in the user guide yet."
            ),
            "modules": "",
            "documented": False,
        },
    },
}


def read_defaults(path: Path) -> dict[str, tuple[str, str, str]]:
    """The defaults in a program's ``ini.cpp`` with their comments: code -> (type,
    text, value), e.g. ``Q68=1;  // int bedload layer: ...`` -> ("int", "bedload
    layer: ...", "1")."""
    found: dict[str, tuple[str, str, str]] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    for match in re.finditer(
        r"^\s*([A-Z])(\d+)\s*=\s*([^;\n]*?)\s*;\s*//\s*(int|double)?\s*([^\n]*)", text, re.M
    ):
        letter, number, value, kind, comment = match.groups()
        comment = comment.strip()
        # (X21 says whether X 21 was given, X21_d is its value)
        if comment and not re.search(rf"^\s*{letter}{number}_\w+\s*=", text, re.M):
            found.setdefault(f"{letter} {int(number)}", (kind or "", comment, value))
    return found


def _title(comment: str) -> str:
    """A short title from a default's comment: its first clause (before the list of
    its values), capitalised."""
    head = re.split(r",\s|;\s|\.\s|:\s*-?\d", comment, maxsplit=1)[0].strip()
    if len(head) > 70:
        head = head[:70].rsplit(" ", 1)[0] + " ..."
    return head[:1].upper() + head[1:]


#: the third fluid of F 300, retired in December 2026: REEF3D does not read F 300 to F 399 any
#: more, W 6, W 7, P 351 and P 352 have no effect without it (the guide may still have them)
_F3 = (300, 305, 306, 310, 321, 322, 323, 350, 360, 361, 362, 369, 370, 371, 374, 375, 378, 379,
       380, 381, 382, 390, 391, 394, 395, 398, 399)  # fmt: skip
THIRD_FLUID = [f"F {n}" for n in _F3] + ["W 6", "W 7", "P 351", "P 352"]

#: commands REEF3D still reads and takes with one value only: the value it stops at, and why
MOVED = {
    "A 226": (1, "the semi-implicit SFLOW is A 210 11, 12 or 13"),
    "A 229": (0, "the wetting and drying of the semi-implicit SFLOW follows A 243"),
    "A 534": (1, "the semi-implicit NHFLOW is A 510 11, 12 or 13"),
}


def read_retired(path: Path) -> dict[str, dict]:
    """The commands ``read_control.cpp`` knows from old files only: those it leaves out with a
    message (``retired_key``), and those it stops at ("is no longer a key: ...")."""
    found: dict[str, dict] = {}
    letter = ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if match := re.search(r"case\s*'([A-Z])'", line):
            letter = match[1]
        match = re.search(r"case\s+(\d+)\s*:(.*)", line)
        if not match or not letter:
            continue
        code = f"{letter} {int(match[1])}"
        if "retired_key(" in match[2]:
            found[code] = {}
        elif why := re.search(r"is no longer a key: (.*?)\s*!!!", match[2]):
            found[code] = {"stops": True, "text": why[1]}
        elif code in MOVED:
            value, text = MOVED[code]
            found[code] = {"stops_at": value, "text": text}
    return found


def _number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def program_defaults(commands: dict, defaults: dict[str, tuple[str, str, str]]) -> list[str]:
    """The default of a command with one value is the program's own, whatever the guide says
    (LAGOON writes it when a command is added). A program that starts with -1 chooses by the
    case: the guide's value stays as the usual one, and the text says so. Returns what changed."""
    changed = []
    written = {code for table in NEWER.values() for code in table} | set(FROM_READER)
    for code, entry in commands.items():
        if code not in defaults or entry.get("values") != 1 or len(entry.get("default", [])) != 1:
            continue
        _kind, comment, value = defaults[code]
        ours, theirs = _number(entry["default"][0]), _number(value)
        if theirs is None or ours is None or ours == theirs:
            continue
        if theirs < 0:
            entry["default_text"] = "chosen by REEF3D for the case"
            continue
        changed.append(f"{code}: {entry['default'][0]} -> {value}")
        entry["default"] = [value]
        entry.pop("default_text", None)
        if not entry.get("documented", True) and code not in written:
            entry["title"] = entry["text"] = ""  # (what the comment says now)
    return changed


def describe_from_defaults(commands: dict, defaults: dict[str, tuple[str, str]]) -> dict:
    """Commands the guides do not describe, with no text of their own: the title and
    text from the comment of their default (``read_defaults``)."""
    for code, entry in commands.items():
        if entry.get("documented", True) or code not in defaults:
            continue
        kind, comment, value = defaults[code]
        if not entry.get("title"):
            text = comment[:1].upper() + comment[1:]
            if not text.endswith("."):
                text += "."
            entry["title"] = _title(comment)
            entry["text"] = text + " Not in the user guide yet."
        if kind and entry.get("values") == 1 and not entry.get("params"):
            entry["params"] = [{"name": "", "type": kind}]
        if (
            entry.get("values") == 1
            and not entry.get("default")
            and re.fullmatch(r"-?[\d.]+(e[-+]?\d+)?", value)
        ):
            entry["default"] = [value]
    return commands


def describe_from_reader(commands: dict, program: str = "reef3d") -> dict:
    """Titles, names and texts for commands the guides do not describe yet
    (FROM_READER, NEWER); the guide's own description, once there, wins."""
    for code, entry in NEWER.get(program, {}).items():
        if code not in commands or not commands[code].get("documented", True):
            commands[code] = dict(entry)
    if program == "reef3d":
        for code, options in CHOICES.items():
            if commands.get(code, {}).get("options"):
                merged = commands[code]["options"] | options
                if all(key.isdigit() for key in merged):  # (in the order of the numbers)
                    merged = dict(sorted(merged.items(), key=lambda kv: int(kv[0])))
                commands[code]["options"] = merged
        for code, (default, text) in CHANGED.items():
            entry = commands.get(code)
            if entry is not None and text not in entry["text"]:
                entry["default"] = [default]
                entry.pop("default_text", None)
                entry["text"] += " " + text
    for code, (title, names, modules, text) in FROM_READER.items():
        entry = commands.get(code)
        if entry is None or entry.get("documented", True):
            continue
        entry.update(
            title=title,
            params=[{"name": n, "type": "double"} for n in names],
            modules=modules,
            text=text + " Not in the user guide yet.",
        )
    return commands


def merge(catalog: dict, source: dict[str, dict], program: str = "reef3d") -> dict:
    """The guide's commands with the reader's counts; commands only the reader knows
    are added, undocumented; commands of the guide the reader no longer has are marked."""
    commands = catalog["commands"]
    for code in [c for c, e in commands.items() if not e.get("documented", True)]:
        if code not in source:  # (neither in the guide nor in the program any more)
            del commands[code]
    for code, entry in commands.items():
        known = source.get(code)
        if known is None:
            entry["in_program"] = False
            continue
        if known["values"]:
            entry["values"] = known["values"]
        entry["repeat"] = entry["repeat"] or known["repeat"]
    for code, known in source.items():
        if code in commands or not known["values"]:
            continue
        commands[code] = {
            "title": "",
            "repeat": known["repeat"],
            "params": [],
            "values": known["values"],
            "options": {},
            "default": [],
            "text": "Not in the user guide yet.",
            "documented": False,
        }
    describe_from_reader(commands, program)
    catalog["commands"] = dict(
        sorted(commands.items(), key=lambda kv: (kv[0].split()[0], int(kv[0].split()[1])))
    )
    return catalog


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("guides", nargs="?", default="~/Codelite/UserGuides")
    parser.add_argument("--reef3d", default="~/Codelite/REEF3D", help="REEF3D source tree")
    parser.add_argument("--divemesh", default="~/Codelite/DIVEMesh", help="DIVEMesh source tree")
    parser.add_argument(
        "--update",
        action="store_true",
        help="no guides: the catalogues as they are take the readers' new commands",
    )
    args = parser.parse_args(argv)
    guides = Path(args.guides).expanduser()
    trees = {"reef3d": Path(args.reef3d).expanduser(), "divemesh": Path(args.divemesh).expanduser()}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (path, start, end, program, file) in GUIDES.items():
        target = OUT / f"{name}.json"
        reader = trees[name] / "src" / "read_control.cpp"
        if args.update:
            if not reader.is_file():
                print(f"{reader} not found: {target.name} kept")
                continue
            catalog = json.loads(target.read_text(encoding="utf-8"))
        else:
            source = guides / path
            catalog = parse(source.read_text(encoding="utf-8", errors="replace"), start, end)
            catalog = {"program": program, "file": file, "source": path} | catalog
        if reader.is_file():
            catalog = merge(catalog, read_source(reader), name)
            if retired := read_retired(reader):
                if name == "reef3d":
                    retired |= {code: {} for code in THIRD_FLUID}
                catalog["retired"] = retired
                for code in retired:  # (not offered any more; a file that has one is told)
                    catalog["commands"].pop(code, None)
            defaults = trees[name] / "src" / "ini.cpp"
            if defaults.is_file():
                values = read_defaults(defaults)
                for line in program_defaults(catalog["commands"], values):
                    print(f"  default of {line}")
                describe_from_defaults(catalog["commands"], values)
        else:
            print(f"{reader} not found: counts from the guide only")
        target.write_text(
            json.dumps(catalog, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"{target.relative_to(ROOT)}: {len(catalog['commands'])} commands")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
