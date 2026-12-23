# Architect: Hans Bihs
"""Wave tank runs with a known answer: the waves of a tank written as REEF3D writes its
gauges (P 51), with the control files of a 2D FNPF flume."""

import numpy as np

from lagoonviz.core.nwt import stokes_second
from lagoonviz.core.waves import wavenumber

CONTROL = """\
C 11 6
C 14 7
B 2 {nx} 1 10
B 10 0 {length} 0 0.1 0 {depth}
M 10 1
"""


def write_tank(folder, waves, time, gauges, eta, length=60.0, depth=1.0, zones=(6.0, 12.0)):
    """A case folder: control files (``waves``: lines of ctrl.txt) and the gauge file.
    ``eta``: a function of (x, t)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "control.txt").write_text(
        CONTROL.format(nx=int(10 * length), length=length, depth=depth)
    )
    lines = ["A 10 3", "B 90 1", "B 98 2", "B 99 2", f"B 96 {zones[0]} {zones[1]}", f"F 60 {depth}"]
    lines += [f"P 51 {x} 0.05" for x in gauges]
    (folder / "ctrl.txt").write_text("\n".join([*lines, *waves, "M 10 1"]) + "\n")
    out = folder / "REEF3D_FNPF_WSF"
    out.mkdir(exist_ok=True)
    text = [f"number of gauges:  {len(gauges)}", "", "x_coord     y_coord"]
    text += [f"{i + 1}\t {x}\t 0.05" for i, x in enumerate(gauges)]
    text += ["", "", "time" + "".join(f"\t P{i + 1}" for i in range(len(gauges)))]
    columns = [eta(x, time) for x in gauges]
    table = np.column_stack([time, *columns])
    text += ["\t".join(f"{v:.9g}" for v in row) for row in table]
    (out / "REEF3D-FNPF-WSF-HG.dat").write_text("\n".join(text) + "\n")
    return folder


def regular_tank(
    folder, height=0.1, period=2.0, kr=0.2, free=0.03, gauges=(10, 10.6, 11.4, 12.5, 14, 16, 19)
):
    """Regular waves: incident, reflected (``kr``), the bound second harmonic of 2nd-
    order Stokes waves and a free one of ``free`` times the wave's amplitude."""
    depth, a = 1.0, 0.5 * height
    omega = 2 * np.pi / period
    k = float(wavenumber(1 / period, depth)[0])
    k_free = float(wavenumber(2 / period, depth)[0])
    bound = stokes_second(k, depth, a)
    rng = np.random.default_rng(4)
    time = np.sort(np.arange(0.0, 90.0, 0.03) + rng.uniform(0, 0.01, 3000))  # uneven steps

    def eta(x, t):
        return (
            a * np.cos(k * x - omega * t)
            + kr * a * np.cos(-k * x - omega * t + 1.0)
            + bound * np.cos(2 * (k * x - omega * t))
            + free * a * np.cos(k_free * x - 2 * omega * t + 2.0)
        )

    return write_tank(folder, [f"B 92 4\nB 93 {height} {period}"], time, gauges, eta)


def irregular_tank(folder, hs=0.06, tp=2.0, kr=0.1, free_long=0.05, duration=900.0):
    """An irregular sea with its bound long waves (second-order theory for every pair of
    components), a part reflected, and free long waves of ``free_long`` times Hs."""
    from lagoonviz.core.nwt import difference_coefficient

    depth = 1.0
    rng = np.random.default_rng(5)
    f = np.linspace(0.7, 1.6, 60) / tp + rng.uniform(-0.004, 0.004, 60) / tp
    f = np.sort(f)
    shape = np.exp(-(((f * tp - 1.0) / 0.15) ** 2))
    a = shape * hs / 4 / np.sqrt(np.sum(shape**2) / 2)
    k = wavenumber(f, depth)
    phase, back = rng.uniform(0, 2 * np.pi, (2, 60))
    low = np.linspace(0.04, 0.2, 30) / tp + rng.uniform(0, 0.003, 30) / tp
    a_low = np.full(30, free_long * hs / 4 / np.sqrt(30 / 2))
    k_low, phase_low = wavenumber(low, depth), rng.uniform(0, 2 * np.pi, 30)
    i, j = np.triu_indices(60, 1)  # f[j] > f[i]
    d = difference_coefficient(f[j], f[i], depth) * a[i] * a[j]
    time = np.arange(0.0, duration, 0.1)

    def eta(x, t):
        out = np.zeros_like(t)
        for n in range(60):
            w = 2 * np.pi * f[n]
            out += a[n] * np.cos(k[n] * x - w * t + phase[n])
            out += kr * a[n] * np.cos(-k[n] * x - w * t + back[n])
        for n in range(30):
            out += a_low[n] * np.cos(k_low[n] * x - 2 * np.pi * low[n] * t + phase_low[n])
        for q in range(d.size):
            m, n = i[q], j[q]
            out += d[q] * np.cos(
                (k[n] - k[m]) * x - 2 * np.pi * (f[n] - f[m]) * t + phase[n] - phase[m]
            )
        return out

    gauges = (12, 12.5, 13.3, 18, 25, 33, 42)
    lines = [f"B 92 31\nB 85 2\nB 93 {hs} {tp}"]
    return write_tank(folder, lines, time, gauges, eta)
