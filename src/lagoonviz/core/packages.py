# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A Python package LAGOON needs and this installation lacks: is it there, and the command
that puts it beside LAGOON. An installation from before a package was needed has not got it."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path


def there(module: str) -> bool:
    """Whether a module can be imported (not imported here)."""
    importlib.invalidate_caches()
    return module in sys.modules or importlib.util.find_spec(module) is not None


def _uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    home = Path.home()
    for place in (home / ".local/bin", home / ".cargo/bin", Path("/opt/homebrew/bin")):
        for name in ("uv", "uv.exe"):
            if (place / name).is_file():
                return str(place / name)
    return None


def install_command(requirement: str) -> list[str] | None:
    """What installs ``requirement`` into the Python LAGOON runs in: its pip, else uv (its
    environments have no pip); None: neither is there, or LAGOON is an app of its own."""
    if getattr(sys, "frozen", False):
        return None
    if there("pip"):
        return [sys.executable, "-m", "pip", "install", requirement]
    uv = _uv()
    return [uv, "pip", "install", "--python", sys.executable, requirement] if uv else None


def install(requirement: str, module: str) -> None:
    """Install a package now (a minute at most, from PyPI); RuntimeError says what went
    wrong."""
    command = install_command(requirement)
    if command is None:
        raise RuntimeError("neither pip nor uv is there to install it")
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(str(error)) from error
    if done.returncode or not there(module):
        lines = [line for line in (done.stderr + done.stdout).splitlines() if line.strip()]
        raise RuntimeError(lines[-1] if lines else f"it ended with {done.returncode}")


__all__ = ["install", "install_command", "there"]
