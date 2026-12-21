# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Plain words for the commands of ctrl.txt and control.txt (no Qt).

The user guides name a command as the code does ("Boundary Condition on Surfside 1",
"Enable ioWave for numerical wave tank"). ``catalog/plain.json`` gives the commands a
new case uses first a label in words, the units of their values, names for the
values and a line of help; the set-up's Guided view shows them, the guide's title
and text stay in its tooltip::

    words = plain("control.txt", "C 11")
    words.label, words.help          # "Side at x start", "Where the waves are made ..."
    words.unit(0)                    # "" (no unit), plain("ctrl.txt", "B 93").unit(1): "s"
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

_FILE = Path(__file__).resolve().parent / "catalog" / "plain.json"


@dataclass(frozen=True)
class Plain:
    label: str
    help: str = ""
    names: tuple[str, ...] = field(default_factory=tuple)
    units: tuple[str, ...] = field(default_factory=tuple)

    def name(self, index: int, fallback: str = "") -> str:
        return self.names[index] if index < len(self.names) else fallback

    def unit(self, index: int) -> str:
        return self.units[index] if index < len(self.units) else ""


@cache
def _all() -> dict[str, dict[str, Plain]]:
    data = json.loads(_FILE.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Plain]] = {}
    for file in ("ctrl.txt", "control.txt"):
        out[file] = {
            code: Plain(
                entry["label"],
                entry.get("help", ""),
                tuple(entry.get("names", ())),
                tuple(entry.get("units", ())),
            )
            for code, entry in data.get(file, {}).items()
        }
    return out


def plain(file: str, code: str) -> Plain | None:
    """The plain words of a command of ``file`` ("ctrl.txt", "control.txt"), or None."""
    return _all().get(file, {}).get(code)


def plain_codes(file: str) -> list[str]:
    return list(_all().get(file, {}))
