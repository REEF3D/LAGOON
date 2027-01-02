# Plots and free surface lines

## Time series

Each **Time series** item is a row in the **Plots** panel under the 3D view, all
rows on one time axis (LAGOON starts with the timeline alone below the 3D view: the
Plots panel comes up when time series are ticked, or with *View → Plots*; the free
surface lines, the run monitor and the Python console likewise): wave gauges (`WSF`), probes, 6DOF motions and velocities,
forces, run-up and bed gauges. A case opened with such files gets them as items by
itself, switched off: tick them in the scene to show their rows and their gauges in
3D. *Add → Time series* adds more. They are named as REEF3D's User Guide names
the print-outs:

| Name | Print-out | File |
| --- | --- | --- |
| Wave gauges, Wave gauges (theory) | P 51, P 50 | `REEF3D_*_WSF/...-WSF-HG(-THEORY).dat` |
| Velocity probe n, ... (theory) | P 65, P 66 | `REEF3D_*_ProbePoint/...-Vel-Probe(-Theory)-n.dat` |
| Point probe n | P 61 | `REEF3D_CFD_ProbePoint/...-Probe-Point-n.dat` |
| Depth-averaged point probe n | P 63 | `REEF3D_SFLOW_ProbePoint/...` |
| Pressure probe n | P 64 | `REEF3D_CFD_PressureProbe`, `REEF3D_NHFLOW_ProbePoint/...-Probe_Press-n.dat` |
| Force box n | P 81 | `REEF3D_*_Force/..._Force-n.dat` |
| Morison force n | P 85 | `REEF3D_*_Force_ALE/..._ALE_Force-n.dat` |
| Run-up gauges, Maximum run-up gauges | P 133, P 134 | `REEF3D_NHFLOW_RUNUP` |
| Cylinder run-up n | P 140 | `REEF3D_FNPF_Runup` |
| Bed level gauges, Bed shear stress gauges, Maximum ... | P 121, P 125, P 122, P 126 | `REEF3D_*_Sediment` |
| Theoretical wave time series n | P 58 | `REEF3D_Log-Wave` (not shown by itself: REEF3D always writes one) |
| Body n forces, Body n motion, Mooring line n | 6DOF | `REEF3D_*_6DOF` |

Tables headed `t` (the probes), headed without the time (the run-up gauges) or not
headed at all (CFD's pressure probes) are read too: the time is their first
column. In the item's properties:

- **File**: which file of the case (gauges, a body's forces or motion, ...).
- **Columns**: which of its columns, e.g. `P1, P4` or `Fx, Fz` (empty: all).
- **Gauges in 3D**: the gauges as staffs in the 3D view, with a dot at the water
  surface that follows the time.

The orange line is the current time. In a plot:

| | |
| --- | --- |
| click or drag | move the time (and the 3D view) there |
| wheel | zoom the time axis |
| right or middle drag | move along the time axis |
| double-click | show everything |

The legend shows each line's value at the current time. Where the run had no gauge, one
is placed afterwards: [below](#gauges-and-sections-after-the-run).

A time series item says how its legend looks: *Line names* (`P1 = gauge 1;
P4 = gauge 4`; also in the figures made from the plots), *Legend* above the
plot, in the plot (its upper right corner) or off, and *Values at the cursor*.

## Gauges and sections after the run

REEF3D's gauges and free surface lines (P 51, P 52, P 56) must be set before a run. LAGOON
reads the same from the outputs of a finished one, for every solver: *Gauges* and *Section*
in the view's bar, or *Add → Gauges after the run…* and *Section after the run…*.

**Gauges**: click the places in the 2D view from above (drag one to move it, right click to
remove it, ++enter++ to go on), then *Read the outputs*. The dialog shows the places as
numbers, to change or to paste from a spreadsheet, the output to read and what besides the
surface elevation is wanted: velocity, water depth and the other variables there are.
*Measured: in the water, at a height z each* makes probes of velocity and pressure in the 3D
output. With *Probe* on, **Over time** in its window does it in one click for the point probed.

**Section**: click a line of two or more points; a flume is taken along its length. Its item
shows, chosen with *Show*,

| | |
| --- | --- |
| Surface elevation | above the still water level |
| Water and bed | the water over its bed: rivers, beaches, floods |
| Water depth | |
| Velocity along it, across it | at the surface, depth averaged for SFLOW; across is positive to the left of the line's direction |
| the other variables | as in the output |

*Lowest and highest* shades what the line covers during the run. **Plot: over time** draws the
whole run in one picture, the place along the line against the time: waves are slanted stripes
whose slope is their speed, a reflected wave slants the other way, a bore bends as it slows
down. A click in it goes to that time. REEF3D's own lines have this too.

With several cases open, **Compare with** reads the same places in another run too: its lines
are dashed in the same row, with bias and RMSE for gauges.

Gauges are kept as tables in the case's `LAGOON_Gauges` folder, in the format of REEF3D's
wave gauges, so everything made for those takes them as well: the
[wave analysis](#wave-analysis), also the one [in a batch](#wave-tanks-in-a-batch) for tanks
without gauges of their own, measured data, figures, reports and campaigns. Sections are in
`LAGOON_Sections`. The case opens with both, switched off. In the properties, *Edit…* changes
the places, *Update* reads outputs written since, *Save table…* writes a CSV file, *Delete…*
removes the item and its file.

Two limits. The outputs' interval is the gauge's: a wave needs some ten outputs a period for
its height, and the peak of an impact falls between two, so pressures and forces of impacts
still need REEF3D's own probes. And the values lie on the surface as it is drawn, between the
grid's points: on a coarse grid crests differ a little from REEF3D's gauge in the cell.

As in REEF3D's files, the elevation counts from the still water level, in CFD it is the
height of the surface itself.


## Vertical profiles after the run

The velocity from the bed to the water's surface at places you click: *Profiles* in the view's
bar, or *Add → Vertical profiles after the run…*. It needs a 3D output (`P 10` in `ctrl.txt`), so
it works for CFD, NHFLOW and FNPF. Click the places in the 2D view from above as for gauges, choose
what to read (the velocity, the pressure, the turbulent energy and the other variables there are),
then *Read the outputs*. The values are taken at the grid's own levels; in CFD only in the water.

The panel **Vertical profiles** has a plot for every place side by side, with the same axes, and
writes the mean over the depth beside its name. In the 3D view the profiles stand at their places;
*Size in 3D* makes them larger. In the properties:

| | |
| --- | --- |
| Show | *Velocity along the flow* goes the way the water does at the place (under waves: to and fro); the velocity across the flow, upwards, in x or y; the speed; the other variables |
| When | the time shown, or the mean of the outputs between *From* and *To* |
| Heights | z, above the bed, or as a share of the depth |
| Lowest and highest | the range of the values at each height between *From* and *To*, shaded |
| Logarithmic law | u = u\*/κ · ln(h/z0), κ = 0.41, through the lower part (*Fitted up to*, a share of the depth), dotted, with the shear velocity u\* and the roughness height z0 |
| Measured file | the height in the first column, counted as in *Heights*, then a column for each place: drawn as rings |
| With | the same places in another run, dashed |
| In one plot | all places together |

*Save table…* writes what is shown as a CSV file, *File → Export figure…* makes a figure of it for a
paper. The profiles are kept in the case's `LAGOON_Profiles` folder.

**Means under waves.** Between trough and crest there is water only part of the time, and a mean
over z there is that of the wet times. *Share of the depth* follows the water up and down and has
no such gap.

**The logarithmic law** needs at least three levels in the part it is fitted to. Where the water
turns back near the bed, or the values do not follow the law (r² below 0.8), none is drawn. Few
levels near the bed give an uncertain u\*: fit a second time with another *Fitted up to* and see
whether it stays.

```python
pier = session.add_vertical_profiles([(5.0, 4.0), (7.5, 4.0)], when="mean over time", log_law=True)
for place in session.data.vertical_curves(pier):
    print(place.number, place.mean, place.fit)      # u* and z0
```

## Discharge and water balance after the run

*Discharge* in the view's bar (or *Add → Discharge through a line…*): click a line of two or
more points across a river, a breach, a harbour mouth; across a flume it is given. LAGOON takes
the velocity over the water's depth from every output and adds up what crosses the line. The
arrow on the line points to where the discharge is positive; *Positive* in the dialog turns it.

*Add → Water balance of an area…* does it for all sides of an area, corners clicked with *Pick in
the view*, or without corners for the whole rectangular domain (but its outermost cells). The
plot shows the net inflow and the change of the volume in the area: where they part, water
comes or goes in another way.

| Columns | |
| --- | --- |
| `Q`, `Q forward`, `Q back` | the discharge [m³/s], and its parts either way |
| `volume` | what has passed since the first output [m³] |
| `area`, `width`, `level`, `velocity` | the wetted section, its mean level and velocity |
| `net inflow`, `inflow`, `outflow`, `side 1` … | of an area, through all sides and each (`x min` … for the domain) |
| `storage`, `storage change`, `water area` | the water in it |
| `unaccounted volume` | found in the area but not come through its sides: rain, seepage, a source, a wave maker or beach in it, or water that the run itself lost or gained |

*Columns* in the properties chooses what is plotted. **Compare with** reads the same line in
another run (dashed). The tables are kept in `LAGOON_Gauges` too, with *Edit…*, *Update*, *Save
table…* and *Delete…* as above.

Which output it is read from matters:

- **SFLOW**: its surface, whose velocity is the mean over the depth.
- **CFD, NHFLOW, FNPF**: the 3D output, of CFD the water alone.
- **NHFLOW and FNPF without a 3D output**: the velocity at the surface stands in for the mean.
  That is right for long waves, 13 % too much for a wave ten times as long as the water is
  deep, half too much for one five times as long, and too much in currents over a rough bed.
  LAGOON says so.

On refined grids (AMR) the refined surface is read, with its cells as fine as they are at the line.

Volumes add up the discharge between the outputs. When these are too far apart for that, or the
flow sets in between the first two, the status bar and the table say by about how much.

Dry land has no part in the wetted section: it is dry up to 1 cm of water, or a little more than the
film the run leaves there (`A 244`, `A 544`). Statistics, differences, sections and maps count alike.

### Discharge and flood of many runs

The same for all runs of a series, with nothing to click: after every run of the
[Run mode](runs.md#post-processing), or with [`lagoon-post`](../reference/cli.md#lagoon-post).

1. Open one run, draw the lines and areas that matter, and give them names.
2. *Post-processing…*, page *Discharge and flood*: *Lines and areas* takes those of that run for all.
   Without that, each run's own are read again.
3. *Post-process its finished runs* in the campaign's right-click menu.

*Discharge and flood* above the queue then has a row per run, after what the campaign varied:

| | |
| --- | --- |
| each line | the highest discharge and when, the one at the end, the volume and how sure it is |
| each area, and the whole domain if you want | net inflow, change of storage, what is unaccounted |
| flooded land | its area, the greatest depth and the highest speed on it |
| largest area under water | at one output, and when |

**Flooded land** was dry at the first output and under water at a later one. A river that starts
empty, or a trench that takes the water out at the domain's edge, counts as well. It is looked at in runs
of SFLOW, NHFLOW and FNPF without waves; *Always* does it with waves (the run-up on a beach) and for CFD.

Into each run's `LAGOON_Post` go the discharge, the balances, the flooded land over time and a map of
the greatest depth on it, and with *GIS maps* those [of the whole run](maps.md#gis-maps-of-the-run). The
lines are placed in every run, so it opens with them; one of the same name that a run has elsewhere stays,
the common one is then called *(series)*. In a campaign's *Results* the numbers can be plotted against what
was varied: *Add a number*, *Flooded land* or the line's name.

## Measured data

A time series item takes a **Measured file** (*…* to choose it; a path relative to
the case folder is kept relative): a text file with the time in the first column
and one column per gauge, separated by spaces, tabs, commas or semicolons; lines
starting with `#` or `%` and a header line of names are allowed. Its columns are
drawn **dashed** in the colour of the line they go with: the column of the same
name (`P1`), else in order (the first value column for the first line plotted).
*Measured columns* says otherwise (`P1 = 2; P4 = G4`), *Measured time shift* moves
the measured times (the moment the wave maker started).

In the row's lower left corner each line is compared with its measurement **over
the time shown** (zoom in to compare a part): RMSE, bias (computed minus measured),
correlation r, Willmott's index of agreement d (1: perfect) and the lag (the shift
of the computed line that matches best; positive: it comes later). Figures made
from the plots draw the measured lines dashed too.

## Free surface lines

**Free surface line** items show the surface elevation along REEF3D's free surface
lines, at the current time: lines along x (P 52, `WSFLINE`), along y (P 56,
`WSFLINE_Y`, *Free surface lines in y*) and NHFLOW's time-averaged lines (P 146,
P 147: one item per line, at the end of its averaging window). A case opens with
them switched off; ticked, they are drawn in the **Free surface lines** panel (a tab
beside the plots), and as lines in the 3D view (*Lines in 3D*). *Lines* picks
some of the lines (`1, 3`); with *Wave theory* on, the theory FNPF wrote is drawn
dashed. The value axis stays fixed while playing, so the waves move through a
steady frame.

## Wave analysis

*View → Wave analysis* works over a time window (the Plots panel's when it opens;
*From*, *to*) with Welch's method (*segments*, half overlapping):

- **Spectra**: the lines ticked (measured ones dashed) and a table of their wave
  parameters: $H_{m0} = 4\sqrt{m_0}$, $T_p$, $T_{m01} = m_0/m_1$,
  $T_{m02} = \sqrt{m_0/m_2}$ from the spectrum; $H_{1/3}$, $H_{max}$, $T_{1/3}$ and
  the number of waves from zero down-crossings.
- **Reflection**: two or three gauges along the wave direction (their x from the
  gauge file), and the water depth (the case's still water level to start with):
  the incident and reflected spectra fitted per frequency (Mansard and Funke; with
  two gauges Goda and Suzuki), $K_r$ and the incident and reflected $H_{m0}$.
  Frequencies at which a gauge spacing is near a multiple of half a wave length
  cannot be separated: shaded, and left out of $K_r$.
  For **regular waves** give their period: the gauges are compared at it over whole
  periods, which a few periods and gauges far apart need. Spectra from a record too
  short for the gauges' distance are refused.
- **Response (RAO)**: a wave gauge in, a motion out (a 6DOF column): gain
  $|S_{xy}|/S_{xx}$, phase (positive: the motion comes later) and coherence; the
  gain is drawn strong where the coherence reaches the value asked for, and the
  largest RAO is given with its period.

*Copy table* puts the numbers on the clipboard (tab separated, for a spreadsheet),
*Save figure* writes the tab's figure as PDF, SVG or PNG. In a script:
`lagoonviz.core.waves` (`zero_crossing`, `reflection`, `regular_reflection`,
`transfer`) and
`lagoonviz.core.analysis` (`spectrum`, `wave_parameters`, `compare`), drawn with
`lagoonviz.render.wave_figures`.

### Wave tanks in a batch

The same for many numerical wave tank runs at once, with nothing to click: after every
run of the [Run mode](runs.md#post-processing), or with
[`lagoon-post`](../reference/cli.md#lagoon-post) from a terminal. LAGOON takes from the
input files the waves (B 92, B 93 or B 91), the test section between the generation zone
and the beach (B 96, B 107, B 108, B 520 with B 521), the bed, and what stands in the
water; from the wave gauges (P 51; with fewer than three, the free surface line P 52) the
surface elevation. It starts when the waves have passed the last gauge.

- **Spectra** and wave parameters of every gauge (`gauges.csv`).
- **Reflection**, $K_r$. Regular waves: the first harmonic of all gauges fitted with an
  incident and a reflected wave. Irregular: Mansard and Funke with the three gauges
  whose spacing suits the spectrum best.
- **Height lost along the tank**, per wave length (numerical damping, friction): regular
  waves, five gauges or more over a wave length.
- **Spurious waves**, those the wave generation should not have made:
    - *regular waves*: the second harmonic along the tank is the sum of the *bound*
      harmonic, which belongs to the nonlinear wave and travels with it (wavenumber
      $2k$), and *free* waves of the same frequency with their own wavenumber. The
      free one running with the waves is spurious; it makes the wave's shape change
      along the tank. Given in % of the wave's amplitude, with the bound one beside
      that of 2nd-order Stokes waves. A 0.1 m, 2 s wave in 1 m of water generated in
      FNPF with linear theory (B 92 2) has 3.2 %, with 2nd-order Stokes (B 92 4)
      0.03 %.
    - *irregular waves*: the long waves below half the peak frequency, split into those
      bound to the wave groups, free ones with the waves (spurious) and free ones back,
      in % of $H_s$; the bound ones beside second-order theory. When the free ones run
      back as large as forth, the beach reflects them and they stay in the tank. Free
      waves above the peak are not judged: they cannot be told from the spectrum's tail.
- **Pictures** of the 3D view at the times asked for.

**Which gauges.** Those in front of the first floating body, structure (forcing, porous
media, piles) or slope; gauges in a body or on dry land are left out. When the gauges
still do not see the same waves (breaking, say), the largest group of neighbours that
do. The notes say which were used; *Gauges* or `--gauges` chooses others.

**Waves on a current.** With a current (B 510 with B 514, B 60) or in a ship's frame the
incident and the reflected wave have different lengths: LAGOON takes the current given,
or the one that fits the gauges. When a current is faster than waves against it, nothing
can come back, and only the incident height is given.

**How sure $K_r$ is.** It comes with a spread: how much it changes when one gauge is left
out, or from the first to the second half of the time window (the waves have not
settled). **No number is given** when an incident and a reflected wave leave more than
10 % of the gauges' first harmonic unexplained (irregular waves: 25 % of the spectra),
when more comes back than goes in, when the spread is above 0.3, or when the run ends
before the waves have passed the gauges. The notes say which it is. Oblique (B 105) and
short-crested waves (B 130) get spectra only.

A tank for this has three gauges about 0, L/10 and L/4 apart and a few more over the beat
length of the second harmonic. Where the gauges cannot tell the waves apart, the notes
give places (P 51) for some that can.

In a script: `lagoonviz.core.nwt.analyse(folder)`,
`lagoonviz.render.post.post_process(folder, Recipe(times=[20, "end"]))`.

Spectra and comparisons with measured data are also made as paper figures: see
[Paper figures](figures.md).
