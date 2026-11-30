# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The entry point of the standalone LAGOON for Windows (packaging/windows/LAGOON.spec).

The folder holds two programs built from this file, sharing one copy of Python and
the libraries:

    LAGOON.exe                                   the window (no console)
    LAGOON.exe C:\\runs\\flume                    opens a case
    lagoon-cli.exe render SOURCE OUTPUT [options]   from a terminal, with messages
    lagoon-cli.exe convert CASE [options]
    lagoon-cli.exe setup CASE [OUTPUT] [options]
    lagoon-cli.exe                               the window too, its log in the terminal

LAGOON.exe takes the same commands, but has no console to print to. The log goes to
%LOCALAPPDATA%\\LAGOON\\lagoon.log (lagoonviz.gui.app.log_file) unless LAGOON_LOG
says otherwise.
"""

from __future__ import annotations

import multiprocessing
import os
import sys

COMMANDS = ("render", "convert", "setup")


def _quiet_streams() -> None:
    """A windowed program has no stdout/stderr (None): a print or a library writing
    there would fail. They go nowhere instead; the log file keeps the messages."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115


def main() -> int:
    # the processes cutting iso-surfaces are this program started again: they run
    # their part and end here (lagoonviz.core.data.cutters)
    multiprocessing.freeze_support()
    _quiet_streams()
    args = sys.argv[1:]
    if args and args[0] in COMMANDS:
        command, rest = args[0], args[1:]
        sys.argv = [f"lagoon-{command}", *rest]
        if command == "render":
            from lagoonviz.render.offscreen import main as run
        elif command == "setup":
            from lagoonviz.render.setup_sketch import main as run
        else:
            from lagoonviz.core.convert import main as run
        return int(run(rest) or 0)
    from lagoonviz.gui.app import main as window

    return int(window(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
