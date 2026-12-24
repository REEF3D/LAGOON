# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Plain words for the commands of ctrl.txt and control.txt (no Qt).

The user guides name a command as the code does ("Boundary Condition on Surfside 1",
"Enable ioWave for numerical wave tank"). ``catalog/plain.json`` (made from
``tools/plain_words.txt``) gives the commands that cases use a label in words, the units
of their values, names for the values and a line of help; the set-up's Guided view
shows them, the guide's title and text stay in its tooltip::

    words = plain("control.txt", "C 11")
    words.label, words.help          # "Side at x start", "Where the waves are made ..."
    words.unit(0)                    # "" (no unit), plain("ctrl.txt", "B 93").unit(1): "s"

It also says when a setting counts, given the others: the peak enhancement ``B 88`` with
"B 90 >0 and B 92 31-59 and B 85 2,21,22" (waves on, irregular, a spectrum that has one).
The Guided view leaves out what does not (:func:`counts`), :func:`why_not` says why::

    counts("ctrl.txt", "B 88", {"ctrl.txt": ctrl, "control.txt": control}, "FNPF")

A condition is commands with the values that make it true: ``>0``, a list and ranges
("1,2,5-8"), or nothing (given at all); joined by "and" and, weaker, "or";
``C:`` before a command is control.txt, ``solver SFLOW,CFD`` the solver. A command that is
not given has its default.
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
    #: when the setting counts, "" always
    when: str = ""
    #: the same of single values, by their number from 0
    value_when: dict[int, str] = field(default_factory=dict)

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
                entry.get("when", ""),
                {int(k): v for k, v in entry.get("value_when", {}).items()},
            )
            for code, entry in data.get(file, {}).items()
        }
    return out


def plain(file: str, code: str) -> Plain | None:
    """The plain words of a command of ``file`` ("ctrl.txt", "control.txt"), or None."""
    return _all().get(file, {}).get(code)


def plain_codes(file: str) -> list[str]:
    return list(_all().get(file, {}))


# ======================================================================== when it counts
@dataclass(frozen=True)
class Condition:
    """One command (or "solver") and the values with which the setting counts."""

    file: str
    code: str
    #: ">0", "1,2,5-8", solver names, or "": given at all
    values: str

    def holds(self, files, solver: str) -> bool:
        if self.code == "solver":
            return solver.upper() in self.values.upper().split(",")
        value = self._value(files)
        if not self.values:
            found = files.get(self.file)
            return found is not None and self.code in found
        if value is None:
            return False
        if self.values == ">0":
            return value > 0
        for part in self.values.split(","):
            low, dash, high = part.partition("-")
            if float(low) <= value <= float(high if dash else low):
                return True
        return False

    def _value(self, files) -> float | None:
        from lagoonviz.core.data.controlfile import catalog_for

        found = files.get(self.file)
        value = found.value(self.code) if found is not None else None
        if value is not None:
            return value
        info = catalog_for(self.file).get(self.code)
        try:
            return float(info.default[0]) if info is not None and info.default else 0.0
        except ValueError:
            return 0.0

    def words(self) -> str:
        """In words: "Waves (B 90) on", "Spectrum (B 85) 2, 21 or 22"."""
        if self.code == "solver":
            return self.values.replace(",", " or ")
        named = plain(self.file, self.code)
        name = f"{named.label} ({self.code})" if named is not None else self.code
        if not self.values:
            return f"{name} given"
        if self.values == ">0":
            return f"{name} on"
        parts = self.values.replace("-", " – ").split(",")
        return f"{name} " + (", ".join(parts[:-1]) + " or " if len(parts) > 1 else "") + parts[-1]


@cache
def parse_when(text: str) -> tuple[tuple[Condition, ...], ...]:
    """A "when" as groups of conditions: one group with all of its own true is enough."""
    groups = []
    for group in filter(None, text.split(" or ")):
        conditions = []
        for part in group.split(" and "):
            words = part.split()
            file = "ctrl.txt"
            if words and words[0] == "C:":
                file, words = "control.txt", words[1:]
            if words and words[0] == "solver" and len(words) == 2:
                conditions.append(Condition(file, "solver", words[1]))
                continue
            values = words[2] if len(words) == 3 else ""
            good = len(words) in (2, 3) and words[0].isalpha() and words[1].isdigit()
            if not good or not (values in ("", ">0") or _is_list(values)):
                raise ValueError(f"not a condition: {part!r}")
            conditions.append(Condition(file, f"{words[0]} {words[1]}", values))
        groups.append(tuple(conditions))
    return tuple(groups)


def _is_list(text: str) -> bool:
    return all(
        low.isdigit() and (not dash or high.isdigit())
        for low, dash, high in (part.partition("-") for part in text.split(","))
    )


def counts(file: str, code: str, files, solver: str = "") -> bool:
    """Whether a setting counts with the others as they are in ``files`` (ctrl.txt and
    control.txt by name, ControlFile or None)."""
    found = plain(file, code)
    return found is None or _holds(found.when, files, solver)


def value_counts(file: str, code: str, index: int, files, solver: str = "") -> bool:
    """Whether one value of a setting counts: the period of B 93 not with a solitary wave."""
    found = plain(file, code)
    return found is None or _holds(found.value_when.get(index, ""), files, solver)


def find(text: str) -> list[tuple[str, str]]:
    """(file, code) of the settings whose plain words have all the words of ``text``,
    those with them in the label first."""
    wanted = text.lower().split()
    if not wanted:
        return []
    ranked = []
    for file, entries in _all().items():
        for code, entry in entries.items():
            label = entry.label.lower()
            everything = " ".join([label, *entry.names, entry.help]).lower()
            if all(word in label for word in wanted):
                ranked.append((0 if label.startswith(wanted[0]) else 1, len(label), file, code))
            elif all(word in everything for word in wanted):
                ranked.append((2, len(label), file, code))
    return [(file, code) for _, _, file, code in sorted(ranked)]


def _holds(when: str, files, solver: str) -> bool:
    groups = parse_when(when)
    return not groups or any(all(c.holds(files, solver) for c in group) for group in groups)


def why_not(file: str, code: str, files, solver: str = "") -> str:
    """What a setting that does not count waits for: "Waves (B 90) on"."""
    found = plain(file, code)
    if found is None or not found.when or counts(file, code, files, solver):
        return ""
    groups = parse_when(found.when)
    missing = [[c for c in group if not c.holds(files, solver)] for group in groups]
    return " and ".join(c.words() for c in min(missing, key=len))
