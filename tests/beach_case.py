# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A beach as SFLOW writes it: a slope with a wall at its side, and water that stands high at
the second output and low again after it, breaking in between. Made up, for the tests of the
shore in the Sea and Harbour looks."""

from pathlib import Path

import numpy as np
from reef3d_fixtures import write_parallel, write_piece

#: the still water, and how much it stands over it at the outputs [m]
LEVEL = 10.0
STANDS = (0.0, 1.0, 0.2, 0.0, 0.0, 0.0)
STEP = 2.0


def bed(x, y):
    """Rising from 5 m under the water to 5 m over it along x; a wall for y > 40."""
    return np.where((y > 40) & (x > 30), 14.0, 5.0 + x / 10.0)


def make(folder: Path, empty=(), without=()) -> Path:
    """``empty``: outputs whose surface is not a number, as some runs begin with;
    ``without``: arrays the free surface does not have."""
    folder.mkdir(exist_ok=True)
    (folder / "ctrl.txt").write_text(f"N 40 3\nP 30 {STEP}\nP 10 1\nA 10 2\n")
    x, y = np.meshgrid(np.arange(0, 101, 2.0), np.arange(0, 61, 2.0), indexing="ij")
    q = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (m.ravel() for m in (q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]))
    t = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    ground = bed(x, y)

    def surface(name, tag, k, height, data):
        out = folder / name
        out.mkdir(exist_ok=True)
        piece = f"REEF3D-SFLOW-{tag}-{k:08d}-000001.vtp"
        points = np.stack([x.ravel(), y.ravel(), height.ravel()], 1).astype(np.float32)
        data = {n: v.astype(np.float32) for n, v in data.items()}
        offsets = np.arange(1, len(t) + 1) * 3
        write_piece(out / piece, "PolyData", points, data, t.ravel(), offsets)
        sizes = {n: (v.shape[1] if v.ndim == 2 else 1) for n, v in data.items()}
        write_parallel(out / f"REEF3D-SFLOW-{tag}-{k:08d}.pvtp", "PolyData", [piece], sizes)

    for k, stands in enumerate(STANDS):
        water = LEVEL + stands
        wet = ground < water - 0.01
        surface("REEF3D_SFLOW_VTP_BED", "BED", k, ground, {"elevation": ground.ravel()})
        flow = np.zeros((x.size, 3))
        flow[wet.ravel(), 0] = 2.0
        breaks = wet & (np.abs(x - 20.0) < 5.0) & (k > 0)
        data = {
            "velocity": flow,
            "eta": np.where(wet, stands, 0.0).ravel(),
            "WL": np.where(wet, water - ground, 0.0).ravel(),
            "breaking": breaks.ravel().astype(float),
            "wetdry": wet.ravel().astype(float),
        }
        data = {name: values for name, values in data.items() if name not in without}
        height = np.where(wet, water, ground) if k not in empty else np.full_like(x, np.nan)
        surface("REEF3D_SFLOW_VTP_FSF", "FSF", k, height, data)
    return folder
