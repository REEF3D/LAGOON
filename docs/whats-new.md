# What's new

The main points of each release on a page; every change is in the [changelog](changelog.md).

## 1.0.0rc5

The first release for everyone, on PyPI, for macOS, Linux and Windows. LAGOON was a viewer for
REEF3D's results; it now goes with a case from the first idea to the figure in the paper.

**Set up**

- **New cases from scenarios**: a wave flume, a beach, a pile, a breakwater, a solitary wave, a dam
  break, a river reach, a weir, floating bodies, scour and more. Say how high the waves are and how
  deep the water is; LAGOON chooses the grid, the zones and the time step, and says why.
- **Guided set-up**: the settings of `control.txt` and `ctrl.txt` by task and in plain words, with a
  sketch of the case, mesh refinement in it, and a check before the run (*Ready to run?*).
- **From the map**: draw the domain on a map, with bathymetry and buildings for it.

**Run**

- **The Run page**: a queue of runs on your computer with progress, gauges and time step as they go;
  at night, or ended by themselves once settled.
- **Campaigns**: many runs from one case and a table of parameters, their results in one table and
  plotted against the parameters.
- **Validation**: cases with a known answer, run on your computer and held against theory and
  measurements.

**Look**

- **Natural water** in the 3D view: *Sea*, *Harbour* and other looks with foam, sun and sky, coasts
  with trees and houses. Films play smoothly between the outputs.
- **Slices at any angle and along a line** you draw: a river's cross-section, the way through a scour
  hole, with the flow in the cut and through it.
- **Vertical profiles** of the velocity at places you click, at a time or as a mean, with the
  logarithmic law, measurements and another run.
- **Same view for another run**: the next run with the same items, colours, cuts and camera, in its
  place or beside it.
- **Difference of two runs**, statistics of a run, gauges, sections and discharge lines placed after
  the run.
- **Large cases** open and play several times faster, in less memory. A case may stay on a cluster.

**Use**

- **Google Earth and GIS**: water, highest depths and flooded land on the real map.
- **Post-processing** of many runs at once: wave spectra, reflection, discharge, flooded land.
- **Case report** as a Word or PDF file; paper figures and films as before.

New here? *Help → First run…* leads from nothing to a figure in about five minutes. To run cases you
need [REEF3D and DIVEMesh](https://github.com/REEF3D) on the computer; to look at results, only
LAGOON.

!!! note "A release candidate"
    The CFD solver's validation cases and the looks on Windows have been tried least. Please tell us
    what does not work: [issues on GitHub](https://github.com/REEF3D/LAGOON/issues).
