# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""CORAL itself on a builder's model: the check before a coupled run (no Qt).

The model is written standalone (in still water, without the coupling to REEF3D)
with ``static`` and ``modes`` into a scratch folder, and CORAL (the standalone
program ``bin/CORAL`` that ``make coral`` builds in REEF3D's source) finds the
static equilibrium under gravity and the first modes about it: their frequencies,
periods, directions and how much of the kinetic energy each direction holds. The
result is compared with the beam estimate of :mod:`.estimate`.

The program is found with :func:`find_coral`: ``preferred`` (a setting),
``LAGOON_CORAL``, ``CORAL`` on the PATH, then ``~/Codelite/REEF3D/bin/CORAL``::

    check = check_model(model)
    check.ok, check.static, check.modes[0].frequency
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from lagoonviz.core.coral.base import reachable

NAMES = ("CORAL",)
#: where a source build of REEF3D puts it, relative to the home folder
BUILDS = ("Codelite/REEF3D/bin", "REEF3D/bin", "bin")


@dataclass
class Mode:
    number: int
    frequency: float  # Hz
    period: float  # s
    direction: str  # "x", "y", "z", "rx", "ry", "rz"
    share: float  # of the kinetic energy in that direction, 0..1


@dataclass
class CoralCheck:
    modes: list[Mode] = field(default_factory=list)
    #: the static equilibrium: "converged ..." or "NOT converged ..."
    static: str = ""
    #: what CORAL printed
    log: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and "NOT" not in self.static and bool(self.modes)

    def fore_aft(self) -> list[Mode]:
        """The bending modes along x (fore-aft), lowest first."""
        return [m for m in self.modes if m.direction in ("x", "ry")]


def find_coral(preferred: str | Path | None = None) -> Path | None:
    """The standalone CORAL program (None: not found)."""
    for given in (preferred, os.environ.get("LAGOON_CORAL")):
        if given:
            path = Path(str(given)).expanduser()
            if path.is_file() and os.access(path, os.X_OK):
                return path
    for name in NAMES:
        found = shutil.which(name)
        if found:
            return Path(found)
    home = Path.home()
    for folder in BUILDS:
        for name in NAMES:
            path = home / folder / name
            if path.is_file() and os.access(path, os.X_OK):
                return path
    return None


def read_modes(path: Path) -> list[Mode]:
    """CORAL's modes.dat."""
    found = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        words = line.split()
        if not words or line.startswith("#"):
            continue
        try:
            number, f, T = int(words[0]), float(words[1]), float(words[2])
            shares = [float(w) for w in words[4:10]]
        except (ValueError, IndexError):
            continue
        direction = words[10] if len(words) > 10 else ""
        names = ("x", "y", "z", "rx", "ry", "rz")
        share = shares[names.index(direction)] if direction in names else max(shares)
        found.append(Mode(number, f, T, direction, share))
    return found


def check_model(
    model,
    executable: str | Path | None = None,
    modes: int = 6,
    folder: str | Path | None = None,
    timeout: float = 300.0,
    files: str = "",
) -> CoralCheck:
    """Run CORAL on the model (module doc); ``folder``: where (default: a scratch
    folder, removed afterwards); ``files``: the folder the model's files are
    relative to (the case's)."""
    program = find_coral(executable)
    if program is None:
        return CoralCheck(
            error="CORAL was not found: build it with 'make coral' in REEF3D's source "
            "(bin/CORAL), or set LAGOON_CORAL to the program"
        )
    check = model.copy()
    check.end = 5 * check.dt
    check.output_dt = check.dt
    scratch = None
    if folder is None:
        scratch = tempfile.TemporaryDirectory(prefix="lagoon-coral-")
        folder = scratch.name
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = reachable(files, folder)
    text = check.text(standalone=True, extra=["static", f"modes {modes}"], files=files)
    (folder / "coral.txt").write_text(text, encoding="utf-8")
    try:
        done = subprocess.run(
            [str(program), "coral.txt"],
            cwd=folder,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        log = done.stdout + done.stderr
        result = CoralCheck(log=log)
        for line in log.splitlines():
            if line.startswith("static equilibrium:"):
                result.static = line.split(":", 1)[1].strip()
        if done.returncode != 0:
            last = [line for line in log.splitlines() if line.strip()]
            result.error = last[-1] if last else f"CORAL stopped (exit code {done.returncode})"
        elif (folder / "modes.dat").is_file():
            result.modes = read_modes(folder / "modes.dat")
        else:
            result.error = "CORAL wrote no modes.dat"
        return result
    except subprocess.TimeoutExpired:
        return CoralCheck(error=f"CORAL took longer than {timeout:g} s")
    except OSError as error:
        return CoralCheck(error=f"CORAL could not be started: {error}")
    finally:
        if scratch is not None:
            scratch.cleanup()


# ---------------------------------------------------------------- CORAL reads it
@dataclass
class CoralRead:
    """What CORAL says of a coral.txt it only reads (``CORAL coral.txt check``)."""

    ok: bool = False
    #: the item CORAL stopped at (index of ``Parts.items()``; -1: none or not known)
    item: int = -1
    #: CORAL's message ("unknown body 'b'"), or why it could not read
    message: str = ""
    #: CORAL's summary of a good read ("2 bodies, 1 constraint equations, 3 loads")
    summary: str = ""
    seconds: float = 0.0


_LINE = re.compile(r"CORAL input, line (\d+) \(([^)]*)\): (.*)")


def read_parts(
    parts,
    executable: str | Path | None = None,
    files: str = "",
    timeout: float = 20.0,
) -> CoralRead:
    """CORAL reads the parts' coral.txt (``CORAL coral.txt check``: the model built,
    nothing run, the panel solver's work left out) and says the first item it
    does not take. The file goes to a scratch folder one item per line (so CORAL's
    line is the item), the files it names where ``files`` says, with ``time ... end
    0`` and no static, modes or statistics (a CORAL without ``check`` then reads it
    and stops too)."""
    program = find_coral(executable)
    if program is None:
        return CoralRead(message="CORAL was not found ('make coral' in REEF3D's source)")
    from lagoonviz.core.coral.parts import _files_at
    from lagoonviz.core.coral.statements import number

    with tempfile.TemporaryDirectory(prefix="lagoon-coral-read-") as folder:
        files = reachable(files, folder)
        lines: list[str] = []
        at: list[int] = []
        for index, item in enumerate(parts.items()):
            if not item.words:
                continue
            words = list(item.words)
            if item.keyword in ("static", "modes", "statistics") or (
                item.keyword == "output" and item.variant == "vtp"
            ):
                words = []
            elif files:
                words = _files_at(item, files).words
            if item.keyword == "time":
                for key, value in (("end", "0"), ("start", "0")):
                    k = words.index(key) + 1 if key in words[:-1] else 0
                    if k and number(words[k]):  # (else CORAL says what is wrong with it)
                        words[k] = value
            lines.append(" ".join(words) if words else "#")
            at.append(index)
        (Path(folder) / "coral.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        start = time.monotonic()
        try:
            done = subprocess.run(
                [str(program), "coral.txt", "check"],
                cwd=folder,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return CoralRead(message=f"CORAL took longer than {timeout:g} s to read it")
        except OSError as error:
            return CoralRead(message=f"CORAL could not be started: {error}")
        seconds = time.monotonic() - start
    log = done.stdout + done.stderr
    if done.returncode == 0:
        summary = ""
        for line in log.splitlines():
            if line.startswith("input coral.txt"):
                summary = line.split(":", 1)[1].strip()
        return CoralRead(True, -1, "", summary, seconds)
    for line in log.splitlines():
        m = _LINE.search(line)
        if m:
            n = int(m.group(1))
            item = at[n - 1] if 0 < n <= len(at) else -1
            return CoralRead(False, item, m.group(3).strip(), "", seconds)
    last = [line for line in log.splitlines() if line.strip()]
    message = last[-1].removeprefix("CORAL: ") if last else f"exit code {done.returncode}"
    return CoralRead(False, -1, message, "", seconds)
