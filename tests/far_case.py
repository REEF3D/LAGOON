# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The same runs near (0, 0) and in full UTM coordinates, as REEF3D would write them (single
precision), for the tests of lagoonviz.core.data.origin."""

from contextlib import contextmanager

import numpy as np
import reef3d_fixtures as made

#: metres of the test runs' own units: cells of some metres, as in the field
WIDE = 25.0
#: where the far one lies: UTM 32N, in Norway
FAR = (569000.4, 6640000.3)


@contextmanager
def written(off=(0.0, 0.0), wide: float = WIDE):
    """What reef3d_fixtures writes within it is ``wide`` times as large and at ``off``."""
    piece, amr = made.write_piece, made.write_amr_grid

    def placed(points):
        out = np.array(points, np.float64)
        out[:, :2] = out[:, :2] * wide + off
        return out

    made.write_piece = lambda path, kind, p, *a, **k: piece(path, kind, placed(p), *a, **k)
    made.write_amr_grid = lambda path, x, y, *a, **k: amr(
        path, x * wide + off[0], y * wide + off[1], *a, **k
    )
    try:
        yield
    finally:
        made.write_piece, made.write_amr_grid = piece, amr


def run(folder, off=(0.0, 0.0), wide: float = WIDE, **options):
    """A run (reef3d_fixtures.make_run) at ``off``, its gauges and free surface lines too, and
    a set-up with its domain."""
    with written(off, wide):
        made.make_run(folder, print_interval=0.5, series=True, profiles=True, **options)
    ctrl = folder / "ctrl.txt"
    asked = [f"P 51 {x * wide + off[0]!r} {y * wide + off[1]!r}" for x, y in made.GAUGES]
    ctrl.write_text(ctrl.read_text() + "\n".join(asked) + "\n")
    for path in folder.glob("REEF3D_*_WSF/*.dat"):
        lines = path.read_text().splitlines()
        for k, (x, y) in enumerate(made.GAUGES):  # (six digits, as REEF3D writes them)
            lines[3 + k] = f"{k + 1}\t {x * wide + off[0]:.6g}\t {y * wide + off[1]:.6g}"
        path.write_text("\n".join(lines) + "\n")
    for path in folder.glob("REEF3D_*_WSFLINE/*.dat"):
        lines = path.read_text().splitlines()
        for k, y in enumerate(made.PROFILE_LINES.values()):
            lines[4 + k] = f"{k + 1}\t {y * wide + off[1]!r}"
        start = next(i for i, line in enumerate(lines) if line.split()[:1] == ["X"]) + 1
        each = 3 if "W 1" in lines[start - 1] else 2
        for i in range(start, len(lines)):
            words = lines[i].split()
            words[::each] = [repr(float(w) * wide + off[0]) for w in words[::each]]
            lines[i] = " \t ".join(words)
        path.write_text("\n".join(lines) + "\n")
    length, width = (made.NX - 1) * wide, (made.NY - 1) * wide
    (folder / "control.txt").write_text(
        f"B 1 {wide}\nB 10 {off[0]!r} {off[0] + length!r} {off[1]!r} {off[1] + width!r} 0.0 6.0\n"
    )
    return folder
