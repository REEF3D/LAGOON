# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A small case of CORAL's helicopter over a deck: its input, its time series and the body
surfaces, as a coupled run leaves them, for the tests of what LAGOON draws of them."""

import numpy as np

ORIGIN = np.array([100.0, 50.0, 20.0])
INPUT = """# a helicopter over a deck
time dt 0.01 end 10
output dt 0.1 file land.dat
fluid_coupling origin 100 50 20
wind steady U 6 z_ref 10 direction 90
body ship mass 1e6 inertia 1 1 1 cog 0 0 1
fluid_body ship own_mass
body heli mass 9000 inertia 1 1 1 cog 0 0 12
heli_rotor mr body heli hub 0 0 14 R 8 blades 4 chord 0.5 rpm 240 mass 9000 \\
  deck ship 0 0 5 size 24 12 along 1 0 0
shape ship stl ship.stl
shape heli stl heli.stl
"""
CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
FACES = np.array(
    [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6)]
    + [(0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
)


def box(size, middle):
    """The triangles (12, 3, 3) of a box."""
    return (CUBE * 0.5 * np.asarray(size, float) + middle)[FACES]


def write_stl(path, solids):
    """An ASCII STL of (name, triangles)."""
    lines = []
    for name, triangles in solids:
        lines.append(f"solid {name}")
        for t in triangles:
            lines += ["facet normal 0 0 0", " outer loop"]
            lines += ["  vertex {:.6f} {:.6f} {:.6f}".format(*p) for p in t]
            lines += [" endloop", "endfacet"]
        lines.append(f"endsolid {name.split()[0]}")
    path.write_text("\n".join(lines) + "\n")


def landing(folder, on_deck=0.6, outwash=22.0):
    """Write the case: the ship heaves, the helicopter flies ahead at 1 m/s, turned by 90
    degrees to the left from 5 s on."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "coral.txt").write_text(INPUT)
    write_stl(
        folder / "ship.stl",
        [
            ("side #808080", box((60, 12, 5), (0, 0, 2.5))),
            ("house #ff0000", box((20, 10, 6), (25, 0, 8))),
        ],
    )
    write_stl(folder / "heli.stl", [("cabin", box((8, 2, 2), (0, 0, 12)))])
    (folder / "REEF3D_CORAL").mkdir()
    t = np.arange(0, 10.01, 0.1)
    names, columns = ["t"], [t]
    motions = {
        "ship": (0 * t, 0 * t, 1 + 0.5 * np.sin(t), 0 * t),
        "heli": (t, 0 * t, 12 + 0 * t, np.where(t < 5, 0.0, 90.0)),
    }
    for body, (x, y, z, yaw) in motions.items():
        names += [f"{body}_{c}" for c in ("x", "y", "z", "roll", "pitch", "yaw")]
        columns += [x, y, z, 0 * t, 0 * t, yaw]
    channels = {"vi": 12.0, "outwash": outwash, "on_deck": on_deck, "jet_x": 0.0, "jet_y": 0.0}
    for name, value in channels.items():
        names.append(f"mr_{name}")
        columns.append(np.full(len(t), value))
    rows = "\n".join(" ".join(f"{v:.10e}" for v in row) for row in np.array(columns).T)
    header = "# REEF3D::CORAL 0.1.0 (Coupled)\n# " + " ".join(names)
    (folder / "REEF3D_CORAL" / "land.dat").write_text(f"{header}\n{rows}\n")
    return folder


def store_bodies(folder):
    """The bodies of the case as REEF3D stores them: the solver's hull, then the shapes."""
    from lagoon_format.store import StoreWriter

    solids = [box((60, 12, 5), (0, 0, 2.5))]
    solids.append(np.concatenate([solids[0], box((20, 10, 6), (25, 0, 8))]))
    solids.append(box((8, 2, 2), (0, 0, 12)))
    meshes = {n: (s.reshape(-1, 3) + ORIGIN).astype(np.float32) for n, s in enumerate(solids)}
    writer = StoreWriter.create(folder / "REEF3D_FNPF.lagoon", "FNPF")
    bodies = writer.body_writer(
        "fnpf_body",
        {n: (p, np.arange(len(p)).reshape(-1, 3), {}, True) for n, p in meshes.items()},
    )
    for step, time in enumerate((0.0, 1.0)):
        moved = {n: (p + [time * n, 0, 0], {}) for n, p in meshes.items()}
        bodies.append(time, step, moved)
    writer.close()
