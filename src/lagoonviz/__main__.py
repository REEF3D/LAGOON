# SPDX-License-Identifier: GPL-3.0-or-later
"""``lagoon`` and ``python -m lagoonviz`` start the LAGOON application; ``lagoon serve``
its server for a LAGOON on another computer (:mod:`lagoonviz.core.remote.server`), which
needs neither Qt nor a GPU and does not load them."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["serve"]:
        from lagoonviz.core.remote.server import main as serve

        return serve(args[1:])
    from lagoonviz.gui.app import main as window

    return window(args)


if __name__ == "__main__":  # not when a process LAGOON starts imports it again
    raise SystemExit(main())
