# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Write lagoonviz/core/coral/keyword_help.py from REEF3D's description of the
CORAL input file (src/coral/io/coral_input.h): per keyword, its lines there (the
syntax and what it does), as the parts editor shows them.

    python tools/coral_keyword_help.py ~/Codelite/REEF3D/src/coral/io/coral_input.h
    ruff format src/lagoonviz/core/coral/keyword_help.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src/lagoonviz/core/coral/keyword_help.py"
START = re.compile(r"^//   ([a-z_0-9]+)\b")


def blocks(header: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    current = None
    for line in header.splitlines():
        if not line.startswith("//"):
            if current is not None and line.strip():
                current = None
            continue
        m = START.match(line)
        if m:
            current = m.group(1)
            found.setdefault(current, []).append("")
        if current is None:
            continue
        text = line[2:]
        text = text[3:] if text.startswith("   ") else text.lstrip()
        if found[current][-1]:
            found[current][-1] += "\n"
        found[current][-1] += text.rstrip()
    return found


def main(path: str) -> None:
    header = Path(path).read_text(encoding="utf-8", errors="replace")
    help_ = {k: "\n\n".join(v) for k, v in blocks(header).items()}
    lines = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        "# Architect: Hans Bihs",
        "# ruff: noqa: E501",
        '"""What each keyword of coral.txt does, as REEF3D describes it',
        "(src/coral/io/coral_input.h; written by tools/coral_keyword_help.py, do not",
        'edit)."""',
        "",
        "HELP = {",
    ]
    for key in sorted(help_):
        lines.append(f"    {key!r}: {help_[key]!r},")
    lines.append("}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(help_)} keywords -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
