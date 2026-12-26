# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Runs on a beach whose depth and flooded land are known at every place."""

import numpy as np
from reef3d_fixtures import write_parallel, write_piece


def slope_run(root, level, frames=5, step=1.0, n=(41, 11), solver="NHFLOW", current=1.0, bed=None):
    """Water at ``level(t)`` over a beach rising from 0 to 2 m over 10 m, 2 m wide, on a grid
    of ``n`` points; the current ``current * depth`` along x."""
    x, y = (a.ravel() for a in np.meshgrid(np.linspace(0, 10, n[0]), np.linspace(0, 2, n[1]),
                                           indexing="ij"))  # fmt: skip
    ny = n[1]
    q = np.array([(i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1)
                  for i in range(n[0] - 1) for j in range(ny - 1)])  # fmt: skip
    triangles = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    ground = 0.2 * x if bed is None else bed(x)
    root.mkdir(parents=True)
    (root / "ctrl.txt").write_text(f"P 30 {step}\nF 60 1.0\n")
    for part, count in (("FSF", frames), ("BED", frames)):
        folder = root / f"REEF3D_{solver}_VTP_{part}"
        folder.mkdir()
        for k in range(count):
            z = np.maximum(level(k * step), ground) if part == "FSF" else ground
            depth = z - ground
            if part == "FSF":
                data = {"velocity": np.stack([current * depth, 0 * x, 0 * x], 1), "eta": z - 1.0,
                        "WL": depth}  # fmt: skip
            else:
                data = {"elevation": ground + 0.01 * k}
                z = ground + 0.01 * k
            data = {n: v.astype(np.float32) for n, v in data.items()}
            name = f"REEF3D-{solver}-{part}-{k:08d}"
            write_piece(folder / f"{name}-000001.vtp", "PolyData", np.stack([x, y, z], 1), data,
                        triangles.ravel(), np.arange(1, len(triangles) + 1) * 3)  # fmt: skip
            sizes = {n: v.shape[1] if v.ndim == 2 else 1 for n, v in data.items()}
            write_parallel(folder / f"{name}.pvtp", "PolyData", [f"{name}-000001.vtp"], sizes)
    return root


def rising(root, top, **more):
    """A beach of 1:5, 2 m wide, under water up to x = 5 at first and x = 5 top at the end."""
    return slope_run(root, lambda t: 1.0 + (top - 1.0) * t / 4, n=(101, 11), **more)
