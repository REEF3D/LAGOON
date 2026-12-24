# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The set-up's plain words: ``tools/plain_words.txt`` into the catalogue LAGOON reads.

    python tools/plain_words.py            # writes catalog/plain.json
    python tools/plain_words.py --left     # the settings still without words, by use

A line of plain_words.txt is one command::

    code | label | units | names | help | when | when a value counts

``C:`` before the code is control.txt; units and names are in the order of the values,
apart by commas; ``when`` says what the setting counts with ("B 90 >0 and B 92 31-59";
see ``lagoonviz.core.data.plain``): else the Guided view leaves it out. The words are
checked against the command catalogue: no more units or names than values, only
commands and choices that exist.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "lagoon-format" / "src")]
CATALOG = ROOT / "src" / "lagoonviz" / "core" / "data" / "catalog"
FORMAT = "code | label | units | names | help | when | when a value counts"
WORDS = Path(__file__).with_suffix(".txt")
ABOUT = (
    "Plain words for the set-up's Guided view, made from tools/plain_words.txt by "
    "tools/plain_words.py: a label, units, names of the values, a line of help and when the "
    "setting counts. The user guide's title and text stay in the tooltip. Architect: Hans Bihs."
)


def read(path: Path = WORDS) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {"control.txt": {}, "ctrl.txt": {}}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        parts += [""] * (7 - len(parts))
        code, label, units, names, text, when, single = parts[:7]
        if len(parts) > 7 or not label:
            raise SystemExit(f"{path.name}:{number}: not {FORMAT}")
        file = "ctrl.txt"
        if code.startswith("C:"):
            file, code = "control.txt", code[2:].strip()
        if code in out[file]:
            raise SystemExit(f"{path.name}:{number}: {code} is there twice")
        entry: dict = {"label": label}
        if units:
            entry["units"] = [u.strip() for u in units.split(",")]
        if names:
            entry["names"] = [n.strip() for n in names.split(",")]
        if text:
            entry["help"] = text
        if when:
            entry["when"] = when
        if single:  # "2: B 92 1-8": the second value counts only then
            pairs = (part.partition(":") for part in single.split(";"))
            entry["value_when"] = {str(int(n) - 1): text.strip() for n, _, text in pairs}
        out[file][code] = entry
    return out


def problems(words: dict[str, dict[str, dict]]) -> list[str]:
    from lagoonviz.core.data.controlfile import catalog_for
    from lagoonviz.core.data.plain import parse_when

    found = []
    for file, entries in words.items():
        for code, entry in entries.items():
            info = catalog_for(file).get(code)
            if info is None:
                found.append(f"{file} {code}: not in the catalogue")
                continue
            count = info.count or len(info.params) or 1
            for what in ("units", "names"):
                if len(entry.get(what, [])) > count:
                    found.append(f"{file} {code}: {len(entry[what])} {what} for {count} values")
            if "names" in entry and len(entry["names"]) < count:
                found.append(f"{file} {code}: {len(entry['names'])} names for {count} values")
            try:
                conditions = [
                    group
                    for text in (entry.get("when", ""), *entry.get("value_when", {}).values())
                    for group in parse_when(text)
                ]
            except ValueError as error:
                found.append(f"{file} {code}: {error}")
                continue
            for group in conditions:
                for one in group:
                    if one.code != "solver" and catalog_for(one.file).get(one.code) is None:
                        found.append(f"{file} {code}: {one.code} is not in the catalogue")
    return found


def main() -> int:
    words = read()
    wrong = problems(words)
    if wrong:
        print("\n".join(wrong))
        return 1
    if "--left" in sys.argv:
        schema = json.loads((CATALOG / "gui_schema.json").read_text(encoding="utf-8"))
        left = [k for k in schema["commands"] if k.split(":")[1] not in words[k.split(":")[0]]]
        print("\n".join(left))
        print(f"{len(left)} of {len(schema['commands'])} settings have no plain words")
        return 0
    data = {"about": ABOUT, **words}
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    (CATALOG / "plain.json").write_text(text, encoding="utf-8")
    print(sum(len(v) for v in words.values()), "settings")
    moved = _levels(words)
    if moved:
        print(f"{moved} settings without words to Expert (gui_schema.json)")
    return 0


def _levels(words: dict[str, dict[str, dict]]) -> int:
    """The Guided view's Basic and Standard show plain words only: a setting without
    them goes to Expert."""
    path = CATALOG / "gui_schema.json"
    text = path.read_text(encoding="utf-8")
    schema = json.loads(text)
    moved = 0
    for key, entry in schema["commands"].items():
        file, code = key.split(":")
        if entry["level"] in ("Basic", "Standard") and code not in words[file]:
            entry["level"] = "Expert"
            moved += 1
    if moved:
        out = json.dumps(schema, indent=_indent(text), ensure_ascii=False)
        path.write_text(out + ("\n" if text.endswith("\n") else ""), encoding="utf-8")
    return moved


def _indent(text: str) -> int:
    second = text.splitlines()[1]
    return len(second) - len(second.lstrip())


if __name__ == "__main__":
    raise SystemExit(main())
