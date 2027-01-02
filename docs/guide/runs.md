# Opening runs

## A case folder

*File → Open case…* takes the folder a REEF3D run wrote into (with its
`REEF3D_*` folders), one of those output folders, or a LAGOON store. *File → Open
output file…* opens one output series: it lists a folder's files as ParaView
does, the numbered files of a series as one line (`REEF3D-NHFLOW-FSF-..pvtp`,
with the number of files, their first and last number and their size) and the
pieces of parallel output (the `.vtp`/`.vtu` next to their `.pvtp`/`.pvtu`) left
out. Double-click a folder to go in (*Up* goes out), a series or a file to open
it with its case. A run can also be opened from a terminal:

```bash
lagoon ~/runs/flume                            # a case folder
lagoon ~/runs/flume/REEF3D_NHFLOW_VTP_FSF      # one output folder
lagoon ~/runs/flume/REEF3D_NHFLOW.lagoon       # a LAGOON store
lagoon figure.lagoon-session                   # a saved session
```

LAGOON reads the output of NHFLOW, FNPF, SFLOW and CFD: the free surface and bed
(VTP), the volume (VTU), AMR surfaces (`REEF3D_<SOLVER>_AMR`), floating bodies and
their mooring lines and nets (6DOF), NHFLOW's membranes (X 330), structures, DEM
elements, ice floes, rod trees and particles, and the text files of wave gauges (`WSF`), free surface lines (`WSFLINE`),
6DOF motions and forces. Each MPI rank's piece is read and joined; the parallel
files (`.pvtu`, `.pvtp`) say which pieces belong together.

On a **curvilinear grid** (`G 50`) the mesh refinement of NHFLOW and SFLOW writes its grids as
structured grids (`.vts`, every node's place), or into the LAGOON store with `P 18`;
the blocks 1 … of a multi-block grid (`G 50 1`) are among them, level-0 grids next
to block 0. The *Free Surface AMR* draws each place once: the cells another grid
shows (`covered`: a finer patch over them, or the ring of block 0, whose cells the
blocks hold) are left out, and the grids of two ranks or two blocks share the
points on their border, without a crack. The bed shown is then that of the AMR
grids (their `bed`): the bed output of a multi-block run holds block 0 alone. Dry
land (*Hide dry land*) is where the elevation is above the bed by REEF3D's thin
film only (5 mm or less).

**Maps of a whole run** are in the LAGOON store of runs that make them, and in the scene
switched off: *Maxima of the run* (SFLOW's `P 112`: the highest water, when it came, the
largest depth and speed, how long a cell was flooded) and *Tidal statistics* (NHFLOW's
`P 160`: amplitude, phase and current ellipse of every constituent, mean levels and
currents). They have all blocks of a multi-block grid. Each cell is drawn in its own
value, and *Hide dry land* leaves out the cells that were never wet.

The *Free Surface AMR* has the **velocity** of the free surface: NHFLOW's top
layer (`u_top`, `v_top`), SFLOW's `u`, `v`, `w`, joined into one vector, to colour
by its magnitude (or a component, `velocity.x`) and to draw as arrows (*Vectors
of*).

A **CFD** run has no free surface file: it opens with its free surface as an
iso-surface of the volume, *Free surface*, where the level set `phi` is 0 (coloured
by the velocity), the volume itself switched off, and its floating bodies. Its
colours come from the water just under the level set's interface band (*Colours
from*: *water side*): inside the band (`F 45` cells) the density is smoothed, so at
`phi` = 0 the pressure carries part of the band's hydrostatic pressure and the
velocity is a blend of water and air, both set by the cell size, with mesh
refinement a step at every block edge. The colours are taken at `phi` = depth
(depth: the band of the grid the surface is on plus 0.3 of its cells; with mesh
refinement each level by its own cells); the pressure also at 2 depth and
extrapolated up to the surface, its hydrostatic part taken out. The velocity is not
extrapolated: in a thin, fast layer (a spillway's chute) 2 depth lies in the slow
flow at the bed. *surface* colours at `phi` = 0 as before.

A CFD run with **VOF-PLIC** (`F 80 4`) has a sharp interface: REEF3D prints its
`phi` as the signed distance to the PLIC planes (REEF3D patch LAGOON/0030), so the
*Free surface* at `phi` = 0 passes through the reconstructed interface, and the
water-side colours come from half a cell under it (no `F 45` band). A PLIC run
written before that has the solver's phase marker as `phi` (+1 water, -1 air,
(vof - 0.5) dz in the interface cells), whose zero lies at the cell centres (flat
terraces at crests and troughs): when it printed the volume fraction (`P 72 1`),
its *Free surface* is the iso-surface of `VOF` at 0.5 (colours at the surface).

An **FNPF or NHFLOW** run that writes its volume (`P 10`) but no free surface
(no `P 180`) opens with the top of its σ-grid volume in the LAGOON store as its free
surface (*free surface (top of the volume)*): `eta` its height over the still water
level (the bed's height plus its still water depth), `depth` the still water depth,
and the volume's variables at the top level. A **flume** (one cell across, or far
narrower than long) opens with its volume and bed instead: from above a flume is a
thin line, and its tank is its side. The top is there to be chosen as a *Free
surface* item's dataset.

With **adaptive mesh refinement**, CFD writes the refined blocks of every output in
`REEF3D_CFD_AMR`: an index per output (`REEF3D-CFD-AMR-<output>.vtm`) and its blocks,
3D grids of half, a quarter, ... of the volume's cell size. LAGOON joins them to the
volume (its label says *with AMR*): the volume's cells under a block are left out,
and so are a block's cells under a finer block. A block's faces take the values of
the cells next to them (the coarser cells' there, or the mean with the next rank's
block), so the free surface has no crack along a block and contour lines go on
across it. The free surface, slices,
iso-surfaces and iso-volumes are then as fine as the refinement, e.g. around a
floating body; *Colour by* `level` shows where (0: the volume's own cells), and the
free surface's *Grid lines* (dark or white) draw where it crosses the cells' faces,
of every level. A run that also writes its free surface (`P 180`) gets it cut from
the volume all the same: REEF3D's `P 180` surface is the level set's zero on the
volume's own cells (level 0) alone; it is in the scene too, *Free surface (level 0)*,
switched off. The item **AMR blocks** (in the scene, switched off) draws the outlines of the blocks,
coloured by their level. Only the blocks an output's index lists are read: a file
left over from an earlier run is not. Streamlines and time series at a point come
from the volume's own cells.

With `P 18` REEF3D writes the blocks into the LAGOON store as well (`P 18 1`:
instead of the files); LAGOON reads them from there the same way.

A CFD run **without refinement** that writes its **free surface at its own outputs**
(`P 180`, usually far more often than the volume) opens with that surface from the store:
*Free surface*, an iso-surface item (`phi` at 0) that is read, not cut, coloured by the
velocity on it. The one cut from the volume is in the scene too, *Free surface (from the
volume)*, switched off: its colours can come from the water below the interface band, and a
path traced film has the water under it; in a smooth film it moves between its outputs too,
the surface of `P 180` goes from output to output. In a tank that is shaken or tilted it is the other
way round, as REEF3D's surface does not move with the tank. The `.vtp` files of `P 180`
(`REEF3D_CFD_FSF`) are for ParaView; LAGOON does not read them.

**NHFLOW's direct forcing solids** (A 581 - A 589 in ctrl.txt) are a *Structures*
item of the case: NHFLOW's file of them (`REEF3D_NHFLOW_FORCING_VTP`, with an STL
and DIVEMesh's solids), or, before a run or when ctrl.txt was changed since, the
boxes, cylinders, jacket members, spheres and wedges built from ctrl.txt.

**CFD's porous structures** (VRANS: boxes B 270, cylinders B 274, wedges B 281 and
B 282, plates B 291 in ctrl.txt, each with its porosity `n`, stone size `d50`, α and
β) are a *Porous structures* item, built from ctrl.txt, before a run and after. Where
they overlap REEF3D gives the cells the later one's material (the boxes first, then
the cylinders, wedges and plates), so a rubble mound is set up as its armour layer's
outline with the filter and the core inside: LAGOON draws each layer as REEF3D fills
it, side by side (a flume's side shows armour, filter and core as bands). Coloured by
`d50` (also `porosity`, or `layer`: the materials numbered as they first appear in
ctrl.txt), half see-through over the flow in them, with *Outlines* where one layer
meets the next (not where a crest's box meets the slope's wedge of the same stones).
A slice through the flume behind it shows the velocity in the stones.

**NHFLOW's porous structures** make one body of their shapes (B 210 - B 219) and
give it layers by the depth below its exposed surface: `B 202 t n d50 α β` a layer
`t` thick, the first the outermost (the armour, then the filter), `B 201` the core
inside. The exposed surface leaves out the faces on the domain's sides, those
between the shapes, the ends in 2D and, with `B 203 1` (the default), the faces on
the bed. The *Porous structures* item shows that body, its outside the armour; a
body that is the same at every y (a breakwater's trunk of boxes, wedges and
cylinders across the flume) shows its layers on its ends, where REEF3D puts them
(it blends them over `B 209` cells; LAGOON draws each boundary half way). NHFLOW's
file of the body (`REEF3D_NHFLOW_VRANS_VTP`) is then not shown besides. With layers
NHFLOW also writes `porosity` into its volume (`P 10`): a slice coloured by it shows
them as the run has them.

**SEASTATE**, REEF3D's spectral wave model, writes maps of the sea state
(`REEF3D_SEASTATE_VTP`): they open as a *Sea state* item, coloured by the
significant wave height `Hs` on the rainbow map (as SEASTATE's own maps), with
arrows where the waves go and dry land left out. *Colour by* offers `Tm01`,
`Tm-10`, `Tp`, `dir`, `spread`, `depth` and whatever the run wrote besides (the
wind `U10x`, `U10y`; coupled to a flow solver, the wave forces `Fx`, `Fy` and the
Stokes transport `MStx`, `MSty`; with rollers `roller`, `Dr`, `Dw`); *Vectors of*
`wave_direction` (unit arrows), `wave_vector` (as long as Hs), `wind`,
`wave_force` and `stokes_transport`, which LAGOON makes from them. SEASTATE's AMR
output (`REEF3D_SEASTATE_AMR`) opens as an AMR surface coloured by Hs, its
refined patches outlined, at the times SEASTATE wrote.

Opening a case adds the case and its main items to the scene: the free surface
(or the Free Surface AMR, when the run wrote one) and the bed, the objects of the same
run (bodies, mooring lines, nets, membranes, structures, DEM elements, ice floes, rod
trees, particles), and its time series and free surface lines. The run's volume is there too,
switched off: tick it (or *Volume* in the toolbar) to show it. When a folder
holds the output of several runs, the run written last is shown. Slices and
iso-surfaces are in the toolbar, streamlines in the *Add* menu.

The solids of the case (a monopile, a breakwater, the blocks that shape a beach)
come from DIVEMesh: LAGOON reads `DIVEMesh_Paraview/REEF3D_Solid.vtp`, which
DIVEMesh writes with every solid of `control.txt`, STL geometries included.
Without it, the common solids are built from `control.txt` itself (boxes,
cylinders, cones, spheres, wedges and polyhedra: S 10, S 32, S 33, S 41 – S 43,
S 51, S 61 – S 63, S 81 – S 84). They are shown as one structure, *DIVEMesh
solids*; the faces that lie in the bed REEF3D writes are left out.

Only the case's own solids are opened. DIVEMesh leaves `REEF3D_Solid.vtp` alone
when a case has no solids, so in a folder where several cases run (your home
folder, say) the file can be another case's. LAGOON passes it over when:

- `control.txt` has no solid commands (S): the case has none;
- DIVEMesh has run since without writing it (its partition and grid preview in
  `DIVEMesh_Paraview` are more than an hour newer);
- the solids lie outside the domain of the run shown (from the run log).

When `control.txt` has changed since DIVEMesh wrote the file, its solids are built
from `control.txt` instead. DIVEMesh's bed (`REEF3D_Topo.vtp`) left over from an
earlier DIVEMesh run is passed over in the same way.

## Time

The timeline steps through REEF3D's outputs. Their times come from the run log
when REEF3D wrote one (`REEF3D_<SOLVER>_run.jsonl`), else from the time in the files
themselves (`P 16 1`, on by default; read of up to 5000 outputs), else from the output
interval in `ctrl.txt` (`P 30`); without any, the outputs are numbered. The case's
*Output interval* property sets the interval by hand where neither the log nor the files
say it.

## Several runs

Open more cases into the same session; each item has a *Case* property naming the
case it shows. [*Same view for another run…*](viewport.md#same-view-for-another-run) opens the next
one with the colours, cuts and camera of this one. *View → Compare side by side* (++ctrl+shift+2++) shows two cases in
two 3D views with linked cameras and time ([The 3D view](viewport.md#compare)).

## The Run mode

**Run** in the toolbar (between *Set-up* and *Results*; *View → Run*,
++ctrl+shift+n++) fills the window with the runs of this Mac:

- **Machine**: this Mac, its cores as blocks (filled while busy), its memory and
  GPU. *Cores for runs* says how many the runs may take together: at first the fast
  ones (Apple silicon: the performance cores), as a run waits for its slowest process.
- **The queue** in four columns: *Waiting*, *Running*, *Done*, *Needs a look*. A card
  per run with its solver, processes (M 10) and cells; while it runs a progress bar,
  the simulation time and the time left; when it went wrong, why in words (the run
  diverged: velocities above N 61 or NaN; the disk is full; the input check; stopped by
  a restart of the Mac, …). Drag a waiting card up or down to change the order; a right
  click on a card has its actions (*Run next*, *Move up*, *Stop*, …). *Clear* takes the
  finished runs out of the queue.
- **The selected run**: how far it is, the free surface at the middle wave gauge (P 51)
  and the time step so far, the Run monitor's warnings, the end of its output (it stays
  where you scrolled to); *Stop*, *Retry* (*Run again*), *Remove* (out of the queue; its
  folder stays), *Show folder* and *Open in Results*.

*Add case…* takes a case folder, *Add the open cases* the cases open in LAGOON, and
in the set-up *Ready to run?* › *Run REEF3D* adds its case (saved first) and shows
the Run mode. LAGOON asks before a run writes over results that are there. The waiting
runs start in their order as long as their processes fit on the free cores (one that
does not fit lets smaller ones past), one run per case folder; *Pause queue* starts no
more. A run starts with the files as they are then, not as they were when it was
added. Before it starts:

- where the grid is missing or older than control.txt, DIVEMesh makes it;
- a case the input check stops (M 10 differing between the files, say), or with more
  processes than the Mac has cores, does not start and says why;
- it waits, and says so, while a program is not found, or while a REEF3D started
  elsewhere (in a terminal) works in its folder.

A run is a small script in the case's `LAGOON_Run` folder (`run.sh`, its output
`run.log`, that of the run before `run-before.log`, its exit code `exit`), started on
its own: it goes on when LAGOON closes, and the queue (kept in LAGOON's application
data, `runs.json`) finds it again when LAGOON opens. Two LAGOON windows show the same
queue. *Stop* tells REEF3D to end; one that writes checkpoints saves where it is first (at
most 90 s; *Stop now* does not wait), another is killed when it has not ended after 10 s. The
Mac stays awake while a run goes on (`caffeinate`). *Programs…* says where REEF3D, DIVEMesh and
mpirun are: found on the PATH, in `~/Codelite` (REEF3D's and DIVEMesh's folders) or
Homebrew's `/opt/homebrew/bin`, or chosen once. Of several REEF3D builds (`bin` from make,
`src/All` and `src/Release` from CodeLite) the newest is taken. The machine's card says when it
was built, in yellow when a newer build is there or the source has changed since.

### Start later, stop early, go on

- **At a set time or by night.** *Schedule…* starts the queue's runs at a day and time, only
  between two times of the day (20:00 and 07:00, say), or both. A right click on a waiting
  card, *Not before…*, does it for one run. Runs that have started go on. LAGOON has to stay
  open; it keeps the Mac awake while runs wait for their time.
- **Ended once settled.** *End it once it has settled* (right click on a card; for a campaign
  *End its runs once they have settled* on its card) ends a run when its gauges, forces and
  body motions change by less than 2 %: with regular waves the last five periods against the
  five before, once the waves have passed the last gauge; in a flow the last fifth of the
  time against the fifth before, once the water has passed through. It counts as finished.
  Irregular waves, a single wave and a decay test do not settle and run to their end.
- **Further than planned.** *Go on…* takes a run that has ended, or was stopped, from where it
  is to a later time; the gauges and outputs are continued, and the view shows the run from its
  start (the stores `*.lagoon-earlier` hold the parts before). For this LAGOON adds a line to
  the `ctrl.txt` of single runs (`P 48 0 1e9`) with which REEF3D saves its whole state at the
  end, in `REEF3D_Checkpoint`. *Schedule…* switches that off; runs of campaigns do not keep
  it, and a coupled run cannot go on. *Run again* starts from the beginning.

### Campaigns: many runs from one case

*New campaign…* (or *Campaign…* in the set-up's *Ready to run?*) makes many runs from a
case and a table of the values that vary:

1. **The case** and a name: the campaign's folder, beside the case, with a case folder
   per run in it (`001_H0.05_T1.5`, …). The case itself is not changed.
2. **What varies**: chosen from the list, or typed (`N 47`, `B 93:2` for the second value
   of B 93, `control B 1`).
    - For a case made from a scenario, the first ones are the scenario's: wave height,
      period, depth, discharge, resolution, the solver, … Each run is set up anew for
      them, so the grid, the zones, the gauges and the simulated time follow. What you
      changed by hand in the files is kept in every run; where that stops something from
      following (a simulated time typed in N 41, say) the dialog says so.
    - Any other number of ctrl.txt and control.txt: only that value changes. M 10 goes
      into both files.
3. **The runs**: *All combinations…* takes the values of each parameter (`0.05, 0.1`,
   `1 to 3 step 0.5`, `5 from 1 to 3`) and makes a run of every combination. Or type
   them, paste cells from Excel, or read a CSV or Excel file whose first line names the
   parameters (*From file…*).

   *Suggested* has the campaigns that suit a scenario: the response curve of a floating box
   over the wave period, the transmission of a breakwater over its crest height.

Every run is checked as it would be made: *Check* says how many cells it has, what the
input check finds, and whether it needs more processes than the Mac has cores. Below the
table are the number of runs and, for cases from a scenario, roughly how long they take
and how much they write (in red when the disk has less free). *Create and queue* makes
the folders, all of them or none, and puts the runs at the end of the queue.
*Elsewhere…* makes the campaign's folder in another place, a larger disk say. Large
input files (bathymetry) are cloned on a Mac's disk and take no extra space.

On the left of the Run mode each campaign has a card with how far it is; a click shows
its runs only.

- *Pause* starts no more of its runs, *Go on* does again; other runs are not affected.
- **When three of its runs in a row fail, a campaign is held**, as the others most likely
  would too: the card says why. *Go on* continues with the next runs.
- A right click: *Add runs…* (the same dialog; the runs that are there stay as they are),
  *Run its next runs first*, *Run again what needs a look*, *Stop the campaign*, *Take the
  campaign out of the queue*.
- *Open a campaign…* brings a campaign's folder back into the queue: what has finished as done,
  the rest waiting until *Go on*.
- Another program that works with the same queue can hold a campaign, until its set-up is approved
  say: the card says which one, and *Go on* is left to it.

The campaign's folder keeps the table (`campaign.csv`), what LAGOON needs to go on with
it (`campaign.json`) and the case as it was (`000_case`): runs can be added even when the
case has been changed or deleted since.

Cases made from a scenario before this version have no record of it: there only single
values can vary.

### The results of a campaign

With a campaign shown, *Results* (beside *Runs*, or in the campaign's right-click menu)
gives a row per run with its parameters and the numbers chosen, and below it a plot.
Finished runs come in by themselves while the others go on.

- LAGOON starts with what the runs wrote: the wave height at up to three gauges, the
  reflection coefficient, the largest force of each force box, the run-up, a floating body's
  motions. The runs of a *Moored floating box* also start with its response per wave
  amplitude (`RAO_heave`, `RAO_surge`) and per wave slope (`RAO_pitch`), those of a *Decay
  test* with the natural period (`heave_Tn`) and the damping ratio (`heave_zeta`).
- *Add number…*: any statistic (mean, significant or largest wave height, period,
  maximum, mean, standard deviation, …) of any time series REEF3D wrote (wave gauges,
  forces, run-up gauges, floating bodies, probes), the reflection and the spurious waves,
  or how long the run took.
- *Formula…*: a column worked out from the others by their short names, e.g.
  `Fx_peak / (1000 * 9.81 * H * d)`. Besides the columns there are `swl`, the still water
  level, and for cases from a scenario its values (`d` the depth, `H`, `T`, …) and `L`,
  the wavelength.
- **over** says which part of each run counts. *The settled part*: the last eight periods
  of regular waves, all but the first quarter of irregular ones, else the whole run. For
  the largest force of the whole run, say, choose *the whole run*.
- **The plot**: a number over a parameter, a line per value of a second one, and all runs
  or only those with one value of a third. Points are joined where nothing else changes
  between them. The mouse on a point names its run; a click selects it.
- A click on a column's head sorts, a right click puts it on the plot or removes it. A
  double click on a run opens it in the Results. **–** is no number; the mouse on it says
  why.
- *Save table…* writes Excel (with a sheet that explains the columns) or CSV, *Save
  figure…* PDF, SVG or PNG, *Copy* puts the table on the clipboard.

What is chosen stays in the campaign's folder (`results.json`).

### Campaigns that look for a goal

*Goal…* in the campaign dialog takes a question instead of a table: *the lowest crest above the
water between 0 and 0.3 m for which the wave height behind it over the one that arrives is at most
0.1*, or *the wave period at which the amplitude in heave is largest*.

1. Choose the parameter and its range, the number that counts (LAGOON lists what the case will
   write: heights and transmission, reflection, forces, motions, scour, run-up), what is wanted
   of it, how close the answer has to be, and the most runs. With three wave gauges or more in
   front of the structure, what passes counts over the wave that arrives there, separated from what
   is sent back: where much is reflected it is smaller than the wave of the input.
2. LAGOON starts with three runs over the range (five for a largest or smallest value). When
   they have finished, it chooses the next from their results, until the answer is known to the
   tolerance. LAGOON has to be open for this; it goes on with it when it is opened again.
3. The campaign's results say what has been found, with the run on the other side of the
   limit: *Crest above the water 0.152 m: … is 0.097 (at 0.147 m it is 0.102)*.

This takes for granted that the number goes one way over the range, or has one peak. The plot
shows whether it does. When a run that is needed fails, the search stops and says so.

### Grid studies

*Grid study…* (in *Ready to run?* and in the campaign dialog) runs the case on three grids
or more and says how large the grid's error is:

1. Choose how many grids, how far apart (1.5 times from one to the next) and which is the
   finest: the case's own, or finer ones. LAGOON says how much work that is together.
2. All directions change alike, the layers in z too. A 2D case stays one cell wide, its
   gauges in the middle of the cell. The time step follows through `N 47`.
3. In the results, plot a number over `dx`. Below the plot stand the observed order of
   convergence, the value without grid error and the uncertainty of the finest grid; the
   dashed line is the fit, its open point the value for dx → 0.

The grid can vary together with other parameters: *a line per* wave height gives an order for
each. The method is that of Eça and Hoekstra (2014); with three grids it is the grid
convergence index (Celik et al. 2008). Where the values do not converge one way, LAGOON says so
and gives three times their range. Grids of several blocks, of a river corridor or with the
extent from `geo.dat` cannot be scaled.

```python
campaign = Campaign("~/runs/flume")
campaign.grid_study(grids=3, ratio=1.5)
campaign.create()
```

#### Campaigns made by a script

A script or another program can make a campaign too: a folder with a case folder for each run, and a
file `campaign.json` that names them, here with a wave height that differs:

```json
{"parameters": [{"key": "H", "label": "Wave height", "unit": "m"}],
 "runs": [{"folder": "001", "values": ["0.10"]}, {"folder": "002", "values": ["0.15"]}]}
```

`parameters` and `values` may be empty lists.

### A case as a report

*File → Case report…*, or *Report…* beside a run in the Run mode, writes a case as a Word or
PDF file for a project report or a paper's appendix:

- what the case is, and its sketch with zones, structures and gauges
- the settings in plain words, by the areas of the Guided set-up, each with its command;
  settings that do not count in this case are left out
- what the input check says, and the grid
- how the run went: REEF3D's version, the computing time, warnings; then the main numbers and
  the time series of gauges, forces and motions
- the discharge through the lines placed in the case, the balance of its areas, and the land that
  was flooded, with a map ([what they are](plots.md#discharge-and-flood-of-many-runs)). The outputs
  are read for it, which may take a while, unless the post-processing has done so
- if you want them: the 3D view as it is now, and the input files

The Word file uses Word's own heading and caption styles, so it takes on the look of the
document it is pasted into. From a terminal: [`lagoon-report`](../reference/cli.md#lagoon-report).

### Validation: cases with a known answer

*Validation…* in the Run mode has cases whose answer is known. REEF3D runs them, LAGOON holds
the results against the reference and says how far off they are:

| Case | Compared with | Solvers |
|---|---|---|
| Regular waves along a flume | Stokes' wave theory | FNPF, NHFLOW, CFD |
| Dam break onto water | Stoker's exact solution (1957) | SFLOW, NHFLOW |
| Run-up of a solitary wave | Synolakis' law (1987) of long waves without friction | NHFLOW |
| Wave force on a large cylinder | diffraction theory (MacCamy and Fuchs 1954) | NHFLOW |
| Level before a broad-crested weir | critical flow over the crest | SFLOW, NHFLOW, CFD |
| Wave forces on a cylinder | measurements of REEF3D's tutorial 11.14 | CFD, NHFLOW |
| Breaking wave forces on a cylinder | measurements of tutorial 11.15 | CFD, NHFLOW |

1. Tick the cases; the quick ones, together a few minutes, are ticked already. *Create and
   queue* makes them as a campaign.
2. Its *Results* have a row per number: REEF3D's, the reference, the difference and what it
   may be. A click shows the curves, the reference broad and grey, REEF3D's on it.
3. After a change of REEF3D, *Run these again…* runs the same cases anew. *beside* then puts an
   earlier validation next to it: *Moved* is how far each difference has moved.

What the differences may be are LAGOON's own limits for these grids, not a judgement of the
solver: a finer grid comes closer.

**Your own cases.** *My cases…* takes a folder with a case folder for each: `control.txt`,
`ctrl.txt`, the measured data as text or CSV (time, value) and a `validation.json`:

```json
{
  "title": "Force on my pile",
  "source": "my flume, 2026",
  "solver": "NHFLOW",
  "compare": [
    {"name": "Force", "series": "Force box 1", "column": "Fx", "unit": "N",
     "data": "force.csv", "waves": true, "limit": 15}
  ]
}
```

`series` and `column` are named as in the plots (*Wave gauges*, `P1`). With `waves` the mean
height from trough to crest counts, else the largest value; `limit` is in %. The measured
series is moved in time to be in step with the run, unless `"shift": false`. For several
solvers give a list and `ctrl.NHFLOW.txt`, `control.NHFLOW.txt` beside `ctrl.txt`.

**Reflection and spurious waves** are those of the [wave tank
analysis](plots.md#wave-tanks-in-a-batch): $K_r$ and its spread, the incident height, the
free second harmonic or the free long waves, and the height lost per wave length. Left
empty, *Gauges* takes the ones in front of a body, structure or slope of the case. When
the gauges do not show one incident and one reflected wave there is no number, and the
mouse on the dash says why.

### Post-processing

*Post-processing…* says what LAGOON makes of a run when it is done: of numerical wave tanks
the wave spectra, reflection and spurious waves
([what they are](plots.md#wave-tanks-in-a-batch)); of rivers, floods and harbours the
discharge, water balance, flooded land and GIS maps
([what they are](plots.md#discharge-and-flood-of-many-runs)); and pictures of the 3D view at the
times given (`20, 40, end`, or `10:20:0.5` for every half second from 10 to 20 s). What
is left empty is worked out from the case. *As in the session* shows every case as a
saved session shows its own: set the view up once, save the session, choose it.

- With *After every run* on, it happens by itself, one run at a time and with a lower
  priority than the simulations. It goes on when LAGOON closes. One that takes longer
  than an hour is ended.
- *Post-process* does it for the selected run, again after a change of the settings;
  *Post-process its finished runs* in a campaign's right-click menu for all of them.
- *Add results…* takes a case that ran elsewhere, on a cluster say, or a folder of such
  cases: they are post-processed, not run. One post-processed before with
  [`lagoon-post`](../reference/cli.md#lagoon-post) brings its numbers along.
- *Show figures* opens the run's `LAGOON_Post` folder.

*Wave tanks*, above the queue, has a row per post-processed run (of the campaign shown,
or all): the incident wave height and its share of the target, $K_r$ and its spread, the
spurious waves, the height lost along the tank, and notes on what could not be told.
*Save table…* writes Excel or CSV; a double click opens the run's results. *Discharge and
flood* beside it is the same for the discharges, balances and flooded land.

## A running simulation

*File → Reload case* (++f5++) reads the case folders again: new outputs of a
running simulation appear, and the scene, time and camera stay. *File → Follow
running simulation* does this by itself whenever the simulation writes, and keeps
the timeline at the newest output.

### Run monitor

The *Run monitor* (a tab beside the plots) shows how the latest run of a case is
going, read every few seconds from its run log (REEF3D_Case) and REEF3D_Log:

- whether it is running, finished, stopped, or **not responding** (no end written
  and no iteration for much longer than one takes: killed, crashed or hanging);
- iteration and simulation time, against N 45 and N 41 of the control file the run
  was started with, as a progress bar;
- the time step, the speed (simulated seconds per wall hour, wall seconds per
  iteration over the last 50), the wall time so far, and the time **to the end**
  with the clock time it will be done;
- the outputs written, and the largest velocity;
- small plots of the time step and the largest velocity over the last iterations.

Warnings say when the time step drops to a tenth of the usual, the largest velocity
rises to five times the usual, a value is NaN, or **ctrl.txt was changed after the
run started**: the run goes on with the copy in REEF3D_Case, and the changed lines
are listed (`-` as the run has it, `+` as ctrl.txt has it now). *Follow* is
*File → Follow running simulation*.

### Cleaning up a case folder

A case folder collects the output of every run started in it: REEF3D overwrites
only the files it writes again, so a shorter run leaves the later outputs of the
one before, another solver's run leaves its folders, and a new LAGOON store renames
the one before to `*.lagoon-earlier`. *File → Clean up case folder* lists what is
not the run shown, by run, with its size: output left over from earlier runs and
earlier stores come ticked, another solver's run is listed but not ticked. *Move to
LAGOON_archive* moves the ticked groups into `LAGOON_archive/<date>/` of the folder,
their paths kept (to be put back by hand); *Delete* deletes them. The run shown, with the
earlier stores it went on from, and DIVEMesh's grid and input files are never offered.

## A case on another computer

Runs on a cluster are often too large to copy. *File → Open case on another
computer…* shows one where it lies: type `user@host:/folder/of/the/case`, as for
`scp` (`host:runs/flume` is a folder in your home folder there). In a terminal or a
script it is an address:

```bash
lagoon ssh://hans@idun/cluster/work/hans/flume
lagoon-render ssh://idun/~/runs/flume view.png --time 120
```

```python
session.open_case("ssh://hans@idun/cluster/work/hans/flume")
```

LAGOON must be installed there too, the same as on your computer (it is checked). Its
end there needs no window, only NumPy and SciPy (180 MB). When it is missing or another
one, LAGOON shows these commands, for the branch you run, with *Copy commands*:

```bash
ssh idun
uv venv --allow-existing ~/lagoon
uv pip install --python ~/lagoon numpy scipy "lagoon-format @ git+https://github.com/REEF3D/LAGOON#subdirectory=lagoon-format"
uv pip install --python ~/lagoon --no-deps "lagoon-viz @ git+https://github.com/REEF3D/LAGOON"
mkdir -p ~/.local/bin && ln -sf ~/lagoon/bin/lagoon ~/.local/bin/lagoon
```

[uv](https://docs.astral.sh/uv/) brings a Python of its own when the cluster's is older
than 3.11. Without uv: `python3 -m venv ~/lagoon`, then `~/lagoon/bin/pip install` in
place of `uv pip install --python ~/lagoon`.

LAGOON then starts `lagoon serve --stdio` on that computer through your own `ssh`,
with your keys and your `~/.ssh/config` (jump hosts, user names, a shared
connection). It reads the output next to the disks and sends what the 3D view
draws: a volume is sliced, and CFD's free surface cut from it, there. It listens on no port, needs no tunnel, and ends with the session or when
the connection drops; one connection serves all cases on the computer.

- Colours, exaggeration, mirror images, calculated fields, cameras and films are
  made on your computer, of what came: changing them sends nothing again.
- A frame is about 10 bytes for each point of a surface on a regular grid (12 MB for
  1.28 million points) and about 25 for an iso-surface: a second or less at
  100 Mbit/s for most. *Memory use → streaming* shows surfaces of more than 2.5
  million points coarser while the time moves. Frames shown before come from memory.
- **Nothing is written there.** The small input files (`ctrl.txt`, `control.txt`,
  the run log, ... up to 2 MB each) are copied for the session, so the set-up is
  shown; saving it, running DIVEMesh or REEF3D or converting the case is
  refused.
- *Reload case* and *Follow running simulation* work as for a case here. The case is
  read again in the background; what is shown stays until it is there, also when the
  computer does not answer.
- **A lost connection is made again by itself** (the line broke, your laptop slept, the
  server was stopped), and the frame asked for comes over the new one; the status bar
  says so. Nothing coming from there for a minute counts as lost. A computer that does
  not answer is tried again after 5 seconds, then 10, 20, up to two minutes; one whose
  connection breaks four times in five minutes is left alone. *Reload case* tries at once.
- If the case has changed there so that its outputs are not the ones you opened (a new
  run in the same folder), LAGOON says so instead of showing the wrong ones: *Reload case*.
- **A password, a second factor, the passphrase of a key**: when ssh asks, LAGOON shows
  its question and passes your answer on; it does not keep it. A connection made again
  by itself does not ask: *Reload case* does. (Windows: ssh asks in the terminal LAGOON
  was started from, if there is one.) To be asked less often, share one connection:
  `ControlMaster auto`, `ControlPath` and `ControlPersist` in `~/.ssh/config`.
- Folders are written as that computer knows them: `idun:~/runs/flume`,
  `idun:~ida/runs`, `idun:$SCRATCH/flume` (if it is set there for programs, not only in
  a terminal). The models of a coupled run are opened one by one.

The server keeps to four threads and four cores, which suits a login node
(`LAGOON_SERVE_WORKERS` there changes it). It lets its memory go after ten minutes
without a request, and ends five minutes after it last heard from your computer, so
nothing stays behind there. If the cluster stops it for taking too much memory, LAGOON
says so. `LAGOON_REMOTE_COMMAND`
says what starts LAGOON there when it is not on the `PATH` or in `~/.local/bin`, and
`LAGOON_SSH` names another ssh program ([Command
line](../reference/cli.md#environment-variables)).

## LAGOON stores

A run converted to the [LAGOON format](format.md) (*File → Convert to LAGOON
format…*, or `lagoon-convert`) is several times smaller and opens faster. A store
in the case folder (`REEF3D_<SOLVER>.lagoon`) is read in place of the VTK files.
REEF3D can also write the store itself during the run (`P 18 1`). A store opened
on its own shows only its solver's run. REEF3D adds an output to the store when it
writes the next one: a store opened just after the run started has no outputs yet;
open it again, or reload, once the run has written more.
