# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A river whose velocity follows the law of the wall."""

import math

import numpy as np
from lagoon_format.store import StoreWriter, sigma_heights

from lagoonviz.core import verticals

SHEAR, ROUGH, WAY = 0.05, 0.001, (math.cos(0.3), math.sin(0.3))


def law(above):
    return SHEAR / verticals.KAPPA * np.log(np.maximum(above, ROUGH) / ROUGH)


def river(folder, outputs=4):
    """Water 1 m deep at x = 0 and 2 m at x = 10, its surface rising and falling by 0.1 m,
    with the law of the wall in the direction WAY; faster from output to output."""
    folder.mkdir()
    x, y = np.linspace(0, 10, 21), np.linspace(0, 4, 9)
    sigma = np.linspace(0, 1, 21) ** 1.5
    bed = np.tile(-1.0 - 0.1 * x, (9, 1))
    writer = StoreWriter.create(folder / "REEF3D_NHFLOW.lagoon", solver="NHFLOW")
    blocks = [((0, 0), (21, 9))]
    variables = {"velocity": 3, "pressure": 1}
    volume = writer.add_output("volume", "sigma", x, y, variables, blocks, sigma=sigma)
    surface = writer.add_output("free_surface", "surface", x, y, {"eta": 1}, blocks)
    for k in range(outputs):
        eta = np.full_like(bed, 0.1 * math.sin(k * math.pi / 2))
        z = sigma_heights(bed, eta, sigma)
        u = (1 + 0.1 * k) * law(z - bed)
        flow = np.stack([u * WAY[0], u * WAY[1], 0 * u], -1).astype(np.float32)
        columns = {"z_bed": bed, "z_surface": eta, "velocity": flow, "pressure": 9810 * (eta - z)}
        volume.append(float(k), k, [columns])
        surface.append(float(k), k, [{"z": eta, "eta": eta}])
    writer.close()
    return folder
