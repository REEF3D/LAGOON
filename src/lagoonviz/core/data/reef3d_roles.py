# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What REEF3D's output folders and files are: solvers, roles and their names."""

from __future__ import annotations

import re

SOLVERS = ("CFD", "NHFLOW", "FNPF", "SFLOW", "POTENTIAL")
#: dataset roles and the scene item kind that shows them
ROLES = {
    "free_surface": "free_surface",
    "bed": "bathymetry",
    "volume": "volume",
    "body": "body",
    "mooring": "mooring",
    "net": "net",
    "membrane": "membrane",  # NHFLOW's membranes (X 330): the fabric, a bag's collar
    "structure": "structure",
    "dem": "dem",
    "ice": "ice",
    "rods": "rods",
    "particles": "particles",
    "amr": "amr",
    "amr_blocks": "amr_blocks",  # CFD's refined blocks: their outlines
    "solid": "structure",  # DIVEMesh's solids (a monopile, the blocks under a beach)
    "forcing": "structure",  # NHFLOW's direct forcing solids (A 581 - A 589)
    "porous": "structure",  # CFD's porous structures (B 270 - B 291), layer by layer
    "topo": "bathymetry",  # DIVEMesh's bed (its topo objects, geo.dat), before a run
    "geodat": "geodat",  # the points of geo.dat, as DIVEMesh reads them
    "seastate": "seastate",  # SEASTATE's maps of the sea state (Hs, Tp, dir, ...)
    "maxima": "seastate",  # SFLOW's maxima of the run (P 112): a map too
    "tidal": "seastate",  # NHFLOW's tidal and long-run statistics (P 160)
    "water_surface": "iso_surface",  # CFD's free surface as REEF3D cut it (P 180), in a store
    "cpm_bed": "bathymetry",  # the bed of CFD's CPM sediment model (its bedload layer)
    "rocks": "dem",  # rocks for the eye on porous (VRANS) structures: LAGOON_rocks.npz
    "boats": "dem",  # boats for the eye in a harbour: LAGOON_boats.npz (as the rocks)
    "moving": "moving",  # a body from a file of its motion (lagoonviz.core.data.moving)
    "marina": "dem",  # pontoons, jetties and piles for the eye: LAGOON_marina.npz (as the rocks)
}
#: maps of a run's cells over all its time (in a store alone), there but switched off
RUN_MAPS = ("maxima", "tidal")
#: roles of the case, not of a run: DIVEMesh's solids and bed, geo.dat's points
CASE_ROLES = ("solid", "topo", "geodat", "forcing", "porous", "rocks", "boats", "marina", "moving")
_FOLDER = re.compile(r"^REEF3D_(?P<solver>[A-Z0-9]+)_(?P<what>VTU|VTP(?:_(?P<tag>[A-Z0-9_]+))?)$")
_SUFFIXES = (".pvtu", ".pvtp", ".vtu", ".vtp", ".vtk")
#: folders of objects in the flow: floating bodies, mooring lines, porous or forced
#: structures, DEM elements (REEF3D_DEM_VTP, written by the DEM for any solver)
_OBJECT_FOLDER = re.compile(
    r"^REEF3D_(?:(?P<solver>[A-Z0-9]+)_)?"
    r"(?P<what>6DOF_VTP|6DOF_Mooring|6DOF_Net|Membrane_VTP|VRANS_VTP|FORCING_VTP|DEM_VTP|ICE|RodTree"
    r"|CPM_Particle|Particles)$"
)
_OBJECT_ROLES = {
    "6DOF_VTP": "body",
    "6DOF_Mooring": "mooring",
    "6DOF_Net": "net",  # nets of bars (X 320): REEF3D-Net-<net>-<output>.vtk
    # membranes (X 330): REEF3D-NHFLOW-Membrane-<membrane>-<output>.vtp, at their own interval
    "Membrane_VTP": "membrane",
    "VRANS_VTP": "structure",
    "FORCING_VTP": "structure",
    "DEM_VTP": "dem",
    "ICE": "ice",  # FNPF ice floes
    "RodTree": "rods",  # rod trees (corals, vegetation): lines with a radius
    "CPM_Particle": "particles",  # CFD's CPM sediment particles (one file per MPI rank)
    "Particles": "particles",  # NHFLOW's Lagrangian particles
}
#: object folders written like the main output: per output a .pvtp and a file per
#: MPI rank, or one serial file per output (not one file per object)
_PARALLEL_OBJECTS = ("CPM_Particle", "Particles")
#: objects shown with the run that wrote them
OBJECT_SHOWN = (
    "body",
    "mooring",
    "net",
    "membrane",
    "structure",
    "dem",
    "ice",
    "rods",
    "particles",
    "water_surface",
    "cpm_bed",
)
#: roles whose files are drawn as they are (no merging of MPI pieces)
PLAIN_ROLES = (
    *("body", "mooring", "net", "membrane", "structure", "dem", "ice", "rods", "particles"),
    "water_surface",
)
#: roles whose outputs have their own interval: their times come from the files
OWN_TIME_ROLES = ("dem", "ice", "rods", "particles", "membrane")
#: roles whose cell data (one value per floe or rod) is shown on their points
CELL_DATA_ROLES = ("ice", "rods", "membrane")
#: folders whose files are numbered one per output (not one per object)
_NUMBERED_FOLDERS = ("DEM_VTP", "_ICE", "RodTree")
_PIECE_STEP = re.compile(r"^(?P<stem>.+?)-(?P<piece>\d+)-(?P<step>\d+)$")
_SERIAL_STEP = re.compile(r"^(?P<stem>.+?)-(?P<step>\d+)$")
#: names of the vectors LAGOON makes from SEASTATE's scalars (not in the files)
_DERIVED = ("wave_direction", "wave_vector", "wind", "wave_force", "stokes_transport")


def _role(what: str, tag: str | None, kind: str) -> str:
    if tag in ("FSF", "FS"):
        return "free_surface"
    if tag == "BED":
        return "bed"
    if what == "VTU" or kind == "UnstructuredGrid":
        return "volume"
    return (tag or "surface").lower()


ROLE_LABELS = {
    "free_surface": "free surface",
    "bed": "bed",
    "volume": "volume",
    "body": "bodies",
    "mooring": "mooring lines",
    "net": "nets",
    "membrane": "membranes",
    "structure": "structures",
    "dem": "DEM elements",
    "ice": "ice floes",
    "rods": "rod trees",
    "particles": "particles",
    "water_surface": "free surface (P 180)",
    "cpm_bed": "CPM bed",
    "amr": "free surface AMR",
    "amr_blocks": "AMR blocks",
    "solid": "solids",
    "forcing": "direct forcing solids",
    "porous": "porous structures",
    "topo": "bed",
    "geodat": "geo.dat points",
    "seastate": "sea state",
    "maxima": "maxima of the run",
    "tidal": "tidal statistics",
    "rocks": "rocks (static)",
    "boats": "boats (static)",
    "marina": "marina (static)",
    "moving": "moving body",
}
