# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Windows icon (.ico) from LAGOON's square icon, at the sizes Explorer, the
taskbar and the Start menu ask for:

    python make_icon.py logo/icon_dark.png build/windows/LAGOON.ico
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def main(source: str, target: str) -> None:
    out = Path(target)
    out.parent.mkdir(parents=True, exist_ok=True)
    art = Image.open(source).convert("RGBA").resize((256, 256), Image.LANCZOS)
    art.save(out, format="ICO", sizes=[(s, s) for s in SIZES])


if __name__ == "__main__":
    main(*sys.argv[1:3])
