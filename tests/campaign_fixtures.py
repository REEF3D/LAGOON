# Architect: Hans Bihs
"""What REEF3D writes for a run of a campaign, made up: a regular wave and its reflection
at three gauges, and a force."""

import math

import numpy as np

from lagoonviz.core.scenarios import wavelength

KR = 0.25
DEPTH = 1.0


def surface(t, x, height, period, kr=KR):
    k, w = 2 * math.pi / wavelength(period, DEPTH), 2 * math.pi / period
    return 0.5 * height * (np.cos(w * t - k * x) + kr * np.cos(w * t + k * x + 0.8))


def write_run(run, height, period, code=0, end=40.0):
    """What REEF3D writes for this wave: three gauges, a force box, a run-up gauge."""
    t = np.arange(0.0, end, 0.02)
    ramp = np.clip(t / 10.0, 0.0, 1.0)  # (the first 10 s are not settled)
    x = (7.3, 15.6, 24.0)
    head = "number of gauges:  3\n\nx_coord     y_coord\n"
    head += "".join(f"{k}\t {v}\t 0.05\n" for k, v in enumerate(x, 1))
    folder = run / "REEF3D_NHFLOW_WSF"
    folder.mkdir()
    columns = [t, *(ramp * surface(t, one, height, period) for one in x)]
    np.savetxt(
        folder / "REEF3D-NHFLOW-WSF-HG.dat", np.column_stack(columns), fmt="%.8g",
        delimiter="\t", header=head + "\n\ntime\tP1\tP2\tP3\n", comments="",
    )  # fmt: skip
    folder = run / "REEF3D_NHFLOW_Force"
    folder.mkdir()
    force = 1000.0 * height * np.sin(2 * math.pi * t / period) - 5.0
    table = np.column_stack([np.arange(t.size), t, force, 0 * t, 0 * t])
    np.savetxt(
        folder / "REEF3D_NHFLOW_Force-1.dat", table, fmt="%.8g", delimiter=" \t ",
        header="x_start xend     y_start y_end     z_start z_end\n0 1 0 1 0 1\n\n\n"
        "it \t time \t Fx \t Fy \t Fz ", comments="",
    )  # fmt: skip
    (run / "LAGOON_Run").mkdir(exist_ok=True)
    (run / "LAGOON_Run" / "run.sh").write_text("")
    if code is not None:
        (run / "LAGOON_Run" / "exit").write_text(f"{code} reef3d\n")
