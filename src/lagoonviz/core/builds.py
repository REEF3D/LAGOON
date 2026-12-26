# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""REEF3D built from its source: which build is the newest, and whether the source has gone
on since.

``make`` puts the program into ``bin``, CodeLite into ``src/All`` or ``src/Release``: a folder
may hold several, and the one LAGOON knew first was not always the last one built.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

#: where REEF3D's source is looked for in the home folder, and the builds in it
SOURCES = ("Codelite/REEF3D", "REEF3D", "Documents/REEF3D", "GitHub/REEF3D")
PLACES = ("bin", "", "src/All", "src/Release", "build")
NAMES = ("REEF3D", "reef3d")
#: source files count as changed when they are so much newer than the program [s] (git and
#: archives write all of them at once, a compiler takes a while)
AFTER = 60.0


def _program(path: Path) -> Path | None:
    return path if path.is_file() and os.access(path, os.X_OK) else None


def _time(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def builds(home: Path | None = None) -> list[Path]:
    """The REEF3D programs built in the home folder, the newest first."""
    home = Path.home() if home is None else Path(home)
    found: dict[tuple[int, int], Path] = {}
    folders = [home / s / p for s in SOURCES for p in PLACES] + [home / "bin"]
    for folder in folders:
        for name in NAMES:
            path = _program(folder / name)
            if path is not None:  # (REEF3D and reef3d are one file on a Mac)
                info = path.stat()
                found.setdefault((info.st_dev, info.st_ino), path)
    return sorted(found.values(), key=_time, reverse=True)


def source_of(program: str | Path) -> Path | None:
    """The folder of REEF3D's source a program was built in; None for one that stands alone."""
    for folder in list(Path(program).parents)[:3]:
        if (folder / "src" / "driver.cpp").is_file() or (folder / "src" / "main.cpp").is_file():
            return folder / "src"
    return None


@dataclass
class Age:
    """How old a program is: when it was built, the newest file of its source, and a newer
    build than it (None: there is none)."""

    program: Path
    built: float
    source: float = 0.0
    newer: Path | None = None

    @property
    def behind(self) -> bool:
        return self.newer is not None or self.source > self.built + AFTER

    @property
    def when(self) -> str:
        return _day(self.built)

    def text(self) -> str:
        """What there is to know in a line; "" when it is the newest there can be."""
        if self.newer is not None:
            return (
                f"The REEF3D in use was built {self.when}. There is a newer one, built "
                f"{_day(_time(self.newer))}: {short(self.newer)}"
            )
        if self.behind:
            return (
                f"REEF3D was built {self.when}, its source has changed since "
                f"({_day(self.source)}): build it again to run with the changes"
            )
        return ""


def _day(when: float) -> str:
    then = datetime.fromtimestamp(when)
    year = "" if then.year == datetime.now().year else f" {then.year}"
    return f"{then.day} {then:%b}{year}, {then:%H:%M}"


def short(path: Path) -> str:
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        return str(path)


def age_of(program: str | Path | None, home: Path | None = None) -> Age | None:
    """How old a REEF3D program is (some thousand files are looked at: 10 to 30 ms)."""
    if program is None or not Path(program).is_file():
        return None
    program = Path(program)
    age = Age(program, _time(program))
    folder = source_of(program)
    if folder is None:
        return age  # (installed: not one of the builds, by choice)
    for part in (folder, folder / "coral"):
        try:
            with os.scandir(part) as files:
                for file in files:
                    if file.name.endswith((".cpp", ".h", ".hpp", ".c", ".metal", ".cu")):
                        age.source = max(age.source, file.stat().st_mtime)
        except OSError:
            continue
    others = [b for b in builds(home) if source_of(b) == folder and _time(b) > age.built + AFTER]
    if others and not os.path.samefile(others[0], program):
        age.newer = others[0]
    return age


__all__ = ["Age", "age_of", "builds", "short", "source_of"]
