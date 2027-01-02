# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The small input files of a remote case, copied into a folder of this session.

The set-up, the georeference, the solver's constants and the run log are read from
ctrl.txt, control.txt, georef.json, REEF3D_Case/, ... in the case's folder. For a case
on another computer these files are sent when it is opened and laid into a folder
here with the same names. The copy is read-only: it is thrown away when LAGOON ends,
and what would be written into it would never reach the case.
"""

from __future__ import annotations

import atexit
import errno
import logging
import os
import shutil
import stat
import tempfile
from pathlib import Path, PurePosixPath

from lagoonviz.core.remote import Address

log = logging.getLogger(__name__)

#: files next to the case's output that are sent when it opens
SUFFIXES = (".txt", ".json", ".dat")
#: REEF3D's run log and the control files each run was started with
RUN_FOLDER = "REEF3D_Case"
RUN_SUFFIXES = (".txt", ".json", ".jsonl")
#: no file larger than this, and no more than this in all
FILE_BYTES = 2 << 20
TOTAL_BYTES = 16 << 20

_ROOTS: dict[Path, Address] = {}
#: copies of cases read again since: the last few stay, for a thread still reading one
_OLD: list[Path] = []
KEPT = 3
_BASE: Path | None = None


def collect(folder: Path) -> tuple[list[tuple[str, float, bytes]], list[str]]:
    """On the server: the input files of a case folder as (name, modification time,
    contents), and the names of those left out as too large."""
    found: list[Path] = []
    try:
        found += [p for p in sorted(folder.iterdir()) if p.suffix in SUFFIXES]
        runs = folder / RUN_FOLDER
        if runs.is_dir():
            kept = [p for p in runs.iterdir() if p.suffix in RUN_SUFFIXES]
            found += sorted(kept, key=lambda p: p.name, reverse=True)  # the latest run first
    except OSError:
        pass
    files, left_out, total = [], [], 0
    for path in found:
        name = path.relative_to(folder).as_posix()
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                continue
            if info.st_size > FILE_BYTES or total + info.st_size > TOTAL_BYTES:
                left_out.append(name)
                continue
            with path.open("rb") as file:  # (one being written may have grown)
                data = file.read(FILE_BYTES)
        except OSError:
            continue
        total += len(data)
        files.append((name, info.st_mtime, data))
    return files, left_out


def lay(address: Address, name: str, files: list[tuple[str, float, bytes]]) -> Path:
    """Here: the files in a new read-only folder called as the case's."""
    global _BASE
    if _BASE is None or not _BASE.is_dir():  # (temporary folders are tidied up by some)
        if _BASE is None:
            atexit.register(clear)
        _BASE = Path(tempfile.mkdtemp(prefix="lagoon-remote-")).resolve()
    plain = "".join(c if c.isalnum() or c in "-_. " else "_" for c in name).strip(". ")
    root = Path(tempfile.mkdtemp(dir=_BASE)) / (plain or "case")
    root.mkdir()
    folders = {root}
    for file, written, data in files:
        parts = PurePosixPath(file).parts
        # (a name is the server's word: never outside the folder)
        if not 1 <= len(parts) <= 2 or any(p in ("..", ".", "/") or "\\" in p for p in parts):
            continue
        if any(":" in p for p in parts):
            continue
        target = root.joinpath(*parts)
        try:
            target.parent.mkdir(exist_ok=True)
            folders.add(target.parent)
            # ("x": ctrl.txt and Ctrl.txt are one file on a Mac: the first stays)
            with target.open("xb") as copy:
                copy.write(data)
            os.utime(target, (written, written))
            target.chmod(0o444)
        except (FileExistsError, UnicodeError, OverflowError) as error:
            log.info("%s: %s not copied here: %s", address, file, error)
        except OSError as error:
            if error.errno == errno.ENOSPC:
                said = "no space left on this computer for the case's input files"
                raise OSError(error.errno, said) from None
            log.info("%s: %s not copied here: %s", address, file, error)
    # what LAGOON itself works out of the results may be kept for the session
    from lagoonviz.core.sampling import GAUGES, SECTIONS
    from lagoonviz.core.statistics import FOLDER
    from lagoonviz.core.verticals import FOLDER as PROFILES

    for name in (FOLDER, GAUGES, SECTIONS, PROFILES):
        (root / name).mkdir(exist_ok=True)
    for folder in folders:
        folder.chmod(0o555)
    _ROOTS[root] = address
    return root


def address_of(path: object) -> Address | None:
    """The case a path in one of these folders is a copy of; None: not in one."""
    if not _ROOTS:
        return None
    path = Path(str(path))
    for root, address in _ROOTS.items():
        if path == root or root in path.parents:
            return address
    return None


def remove(root: Path) -> None:
    """The copy of a case that was closed or read again (deleted a little later)."""
    if root in _ROOTS and root not in _OLD:
        _OLD.append(root)
    while len(_OLD) > KEPT:
        old = _OLD.pop(0)
        _ROOTS.pop(old, None)
        _delete(old.parent)


def clear() -> None:
    global _BASE
    _ROOTS.clear()
    _OLD.clear()
    if _BASE is not None:
        _delete(_BASE)
        _BASE = None


def _delete(folder: Path) -> None:
    for where, _folders, files in os.walk(folder):
        os.chmod(where, 0o755)
        if os.name == "nt":  # (a read-only file is not deleted there)
            for file in files:
                os.chmod(os.path.join(where, file), 0o644)
    shutil.rmtree(folder, ignore_errors=True)
