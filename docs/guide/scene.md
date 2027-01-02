# Scene items

Everything shown is an item in the **Scene** panel: the cases, the surfaces and
volumes drawn from them, the time series and free surface lines plotted from them. The
*Add* menu (and the toolbar, for the common ones) adds items; ++delete++ removes
the selected one (a case with all the items that show it), and *Edit → Undo*
(++ctrl+z++) takes back any change. The check
box beside an item shows or hides it.

Select an item to change it in the **Properties** panel. Each change runs as a
command: it can be undone, it shows in the Python console, and it is in the
script the session writes ([Scripting](../scripting.md)). When the 3D view cannot
show an item (a frame that cannot be read), its Properties say why at the top, in
red, until it is shown again. Another *Dataset* (or case) keeps what the item is
coloured, cut and drawn by where the new output has it, and takes the output's own
otherwise.

## Kinds of items

| Item | Shows |
| --- | --- |
| Case | a REEF3D run; its *Vertical scale* and *Mirror in y* apply to all its items |
| Case set-up | the input files' domain, sides, relaxation zones, gauges, probes, bodies ([Case set-up](setup.md)) |
| DIVEMesh grid | the grid lines on the faces of the domain, the MPI partition ([Case set-up](setup.md)) |
| geo.dat points | the points of `geo.dat`, coloured by height, with their number and spacing ([Case set-up](setup.md#the-points-of-geodat)) |
| Background map | a map or satellite image round a georeferenced case, under the set-up and the results ([Maps](maps.md#background-maps)) |
| Free surface | the water surface, coloured by a variable or plain |
| Free Surface AMR | the free surface of an adaptive-mesh run, finer patches over coarser ones, with the patch outlines; *AMR patches* off shows the base grid (level 0) alone, *Grid lines* draws the cells of every level |
| Bed | the bathymetry, coloured by its still water depth in `seabed` (blues under water, sand above), of every solver: where the output has no depth (SFLOW, CFD, DIVEMesh's bed) LAGOON makes it from the still water level; of a CFD run, which writes none, the floor of its volume (or the zero level of `topo`) |
| Statistics | a map of an output over a time window: max, min, mean, time of the maximum, Hs, arrival and duration of the water, maximum inundation ([Statistics over time](#statistics-over-time)) |
| Difference | one run minus another: water level, depth, velocity, bed, highest values ([Difference of two runs](#difference-of-two-runs)) |
| Volume | the outside of the volume output; *Outline* draws the edges of its box (dark or white), also while the volume is switched off (then nothing of it is read); *Outside* off draws the outline alone |
| Slice | the volume cut by an x, y or z plane, at any angle, or upright along a line |
| Iso-surface | where a variable of the volume has a given value (*Grid lines*: where it crosses the cells); on the free surface or the bed, the line where it has it |
| Sea state | SEASTATE's map of the sea state: Hs, periods, direction, with arrows where the waves go ([Opening runs](runs.md)) |
| Iso-volume | the part of the volume where a variable lies in a range (the water of a CFD run: phi from 0 up); on the free surface or the bed, the part of the surface in the range |
| Streamlines | lines along a vector field, through the volume, in a plane or on the free surface |
| Time series | wave gauges, 6DOF motions or forces, plotted under the 3D view |
| Free surface line | the surface along the lines of `WSFLINE`, with the wave theory (FNPF) |
| Bodies, Mooring lines, Nets, Structures | floating bodies, their moorings and nets (coloured by tension), fixed structures |
| Membranes | NHFLOW's membranes (X 330, `REEF3D_NHFLOW_Membrane_VTP` or the store): the fabric, coloured by `dp`, `tension`, `load`, ...; a flexible bag's collar (`collar D ...` in membrane.dat) as a pipe of diameter D along its top edge, which REEF3D does not write |
| DEM elements, Ice floes, Rod trees, Particles | the objects of those modules, with trails for DEM and particles (CPM parcels need REEF3D's parcel numbers, `id`); particles of a fixed size on screen or, *Size* radius, as large as they are in the model (times *Radius scale*); *Draw as* spheres: round, lit balls in the model, of *Sphere radius* (box and slider) or, with *Size* radius, each its own |
| CPM bed | the bed of CFD's CPM sediment model (Q 58, `REEF3D-CFD-CPM-Bed-*.dat` of the ranks as one surface): its level, the bed shear stress `tau` and its change since the first output, `bed_change` (the default colour) |

### A body moved by a file

*Add → Moving body from a file* puts a body into the results that did not float in the run: a
kayak whose way was worked out afterwards, a drifting container, a measured vessel. Its
**Motion file** is a table (CSV, or columns of numbers) with a line of names:

```
t [s], x [m], y [m], z [m], roll [rad], pitch [rad], yaw [rad]
27.00, 245.64, -111.29, 4.774, 0.000, 0.000, 2.496
```

The names may come in any order; `surge`, `sway`, `heave`, `phi`, `theta`, `psi` and `heading` are
known too, and what is missing is 0. The times are the run's, the places are in its coordinates.
The turns are right-handed about x (ahead), y (to port) and z (up), so a positive pitch puts the
bow down; they are in degrees unless the header or *Angles in* says radians. The **Shape** is
LAGOON's slalom kayak with its paddler, or an STL file whose origin is the point in the table.
In the Sea and Harbour looks the body throws white water where it passes the water fast enough,
like a hull of the run.

```python
kayak = session.add_moving_body("kayak.csv")                 # in the case folder
boat = session.add_moving_body("boat.csv", "hull.stl", time_shift=12.0, angles="radians")
```

!!! warning "Not part of the simulation"

    The water does not feel the body, and LAGOON does not check whether its motion is possible.

## Colours

Surfaces, slices and objects share these properties:

- **Colour by**: a variable of the output (a vector's magnitude, or one of its
  components, `velocity.x`), or **Solid colour**: the item in one colour (stored as
  `none`).
- **Colour** (shown with Solid colour): *automatic* (the material's colour, else the
  kind's own: a bed sand, the water blue), or one from the swatch menu: the paper
  palette (a set-up figure's colours: stone blue, rock grey, mole brown, sand, core,
  deep sea, light water, accent orange, ...), the materials' colours, the colours
  chosen lately, or *More…* (any colour, with a hex field). *Use for every <kind>*
  gives every item of the kind the same colour, as one undo step (all moles brown).
  A colour chosen is drawn by every look as it is (path tracing and Blender too: a
  bed in a solid colour is not dressed as land). In a script:
  `session.set_solid_color(item_id, "#6e6250", same_kind=True)`.
- **Colour map**: `reef3d`, `ocean`, `tension`, `lagoon_blue`, `balance`,
  `viridis`, `rainbow` (Google's Turbo without its darkest ends, yellow and orange
  wider), `turbo` (Turbo whole, from near-black blue to dark red), `sand`, `seabed`,
  `greys`, `white`. The free
  surface, volume, slices, iso-surfaces, iso-volumes and streamlines start with
  `reef3d`; the bed (coloured by its depth) and geo.dat's points with `seabed`, a chart's colours: blues
  below the still water level (the deep water darkest), sand above it (the shore
  lightest). Its two halves meet at the still water level wherever that lies in
  the range (the run's, or ctrl.txt's F 60 before a run), also on the colour bar;
  coloured by the depth they meet at 0 m (water the positive side), by anything
  else at 0 (a bed's change: erosion blue, deposition sand). Its automatic range
  is not made symmetric around zero.
- **Automatic range** is fitted to every frame shown, as *Fit range to this frame*
  would be: playing, the colours follow the values of each output, and *Range min*
  and *Range max* show the frame's range. For the same colours at every time (a
  film to compare outputs), switch it off. *Range from*: the 1st to the 99th percentile, symmetric around zero
  when the values change sign (the default: strong colours, still water white in
  the diverging maps, a single spike does not wash them out), or the lowest to the
  highest value, as ParaView (every extreme in range, e.g. the deepest scour). Switched off, *Range min* and
  *Range max* hold. *Fit range to this frame* sets them to the current output.
  They show six significant digits (`1.15e-06`, `0.000156909`, `2.448`), so the
  tiny values of k, epsilon and the eddy viscosity can be read and typed; their
  arrows step by a tenth of the range's order of magnitude.
- **Range [%]** scales the automatic range: 100 % runs from the lowest to the
  highest value, 95 % from 0.95 × min to 0.95 × max (values beyond take the colours
  at the ends), 50 % brings out the small waves. *Fit range to this frame* uses it
  too.
- **Opacity**: a transparent free surface shows the bed under it.
- **Colour bar**: whether the item has one, under the 3D view, on films and in
  figures. *Bar title* (empty: name · variable; `$\eta$ [m]` for symbols), *Bar
  numbers* (auto, integer, 1 to 3 decimals, scientific) and *Bar ticks* (0: the
  ends under the view and on films, round numbers in figures; 1: the ends and the
  middle; 2 to 11: that many, evenly spaced) are the bar's in all of them.
- **Contour lines of** a variable, and how many. With contour lines of the
  variable it is coloured by, a figure's colour bar marks each line's level with a
  thin line across it.
- **Colour bands**: the colours in steps between round levels of the variable it
  is coloured by (filled contours, as a printed map), at the levels its contour
  lines of that variable have. Its colour bar is in steps too, under the view, on
  films and in figures: numbered at round values, ending in a point where the
  frame's values go beyond the colour range. A fixed colour range keeps
  the bands' colours from frame to frame.
- **Vectors of** a vector field and the arrows' colour: `velocity (white)`,
  `velocity (black)` or `velocity (grey)`; then how many arrows, and their length. They are spread over the area the surface covers, so a river in a
  wide domain gets them all on its water; the longest reach about the next arrow.
- **Flow texture of** a vector field (free surface, Free Surface AMR, bed, slices):
  the flow drawn as streaks over the whole surface, line integral convolution (LIC)
  as in ParaView. Noise is smeared along the flow, so eddies, separation and rip
  currents show at once where arrows sample the flow and streamlines pick a few
  lines. Over a surface it is the horizontal flow, on a slice the flow in its plane
  (its vertical part exaggerated as the slice). The streaks darken and lighten the
  item's own colours (*Texture strength*); *Streak length* is how far each reaches,
  *Texture size* its pixels along the longer side (600 takes about a second a
  frame; it is made beside the window, coarser while the time moves). *Flowing
  streaks* move downstream from frame to frame, so a film shows which way the water
  goes. Films and stills show it too, and path tracing with Blender lays it over
  the item. Not on iso-surfaces (curved every which way) or the volume.

Bodies, structures and the other objects have a **Material** (steel, offshore
structure, concrete, rock, ice, wood): its colour, and how the
[cinematic looks](cinematic.md) draw it. *Offshore structure* is painted steel in
offshore yellow, as platforms, jackets and buoys are. **Shadow** (on by default)
switches off the shadow an object casts in the sun's looks and in path tracing: it
is still lit, but the bed, the water and other objects under it are not darkened.

## Statistics over time

*Add → Statistics* makes a map of a surface output over a time window (the free
surface, else the bed; the arrow of the button, or the Add menu's list, chooses
another): it reads every output of the window once (a progress dialog, which can
cancel) and keeps the map in the case's `LAGOON_Statistics` folder, so it opens
again at once, in this session or the next. The map is the same at any time; it
lies at the mean height of the surface over the window. Per point:

| field | what |
|---|---|
| `<v>_max`, `<v>_min`, `<v>_mean` | of each variable (a vector: its magnitude), e.g. `velocity_max`, `eta_max` |
| `<v>_time_of_max` | when the maximum came [s] |
| `<v>_change` | the last output minus the first: a bed's `elevation_change` is its erosion (< 0) and deposition (> 0) |
| `Hs` | the significant wave height Hm0 = 4 σ(η) over the window: wave penetration, harbour agitation (FNPF, NHFLOW, SFLOW free surfaces) |
| `eta_range`, `setup` | the highest crest to the lowest trough, the mean water level |
| `first_wet` | when the water first arrived [s] (empty where it never did) |
| `wet_duration` | how long it stayed [s] |
| `ever_wet` | 1 where the water ever came: the maximum inundation (*Hide never wet* leaves the rest out) |
| `max_depth`, `max_level` | the deepest water, the highest water level: run-up |

Wet means a water depth above *Wet from* (0.01 m, or a little more than the film the run
leaves on dry land, `A 244` or `A 544`; the depth is NHFLOW's `WL`, SFLOW's `waterlevel` or
FNPF's `depth` + `eta`), else `wetdry`. Waves and velocities count
only while wet. Each output stands for the time half-way to its neighbours. *From*
and *To* set the window (leave out the start-up; *To* 0: the last output),
*Variables* which variables; the defaults are eta, velocity and the water depth
(`WL`, `waterlevel`, `depth`), a bed's elevation. Changed,
the map is made again with *Compute*. The outputs must keep their points (not AMR
surfaces, whose patches move). In a script: `session.add_statistics(source="nhflow_free_surface",
start=60.0)`.

## Vertical scale

Waves are small next to the length of a domain. The case's *Vertical scale*
stretches the heights of all its items about the still water level (surface, bed,
bodies, the volume, slices, iso-surfaces, gauges alike). With *Sync* off on an
item, that item gets its own scale: the free surface, the bed, the volume and what
is cut from it each have the slider. The volume's outside has contour lines and
arrows like the free surface and the Free Surface AMR (*Contour lines of*, *Vectors of*). The free surface can leave out dry land (*Hide dry land*, on by default),
so only the wet free surface shows: FNPF's surface where it has no water depth,
NHFLOW's and SFLOW's over their dry cells (`wetdry`), the AMR surface likewise.
The bed can leave out what is under still water (*Hide wet land*).

## Mirror in y

A run of half a symmetric domain (a structure in the middle of a flume, its
symmetry plane a wall of the domain) is shown whole with the case's *Mirror in y*:
*lower side* or *upper side* mirrors every item of the case about that side of the
domain in y (control.txt's B 10 when the results lie in it, else the results'
own side). A surface whose points stop short of the plane (the cells' centres) is
joined to its image across it. The image's `v`
and the y components of vectors (`velocity.y`) change sign, vorticity's x and z
components too (a pseudo-vector); probes read the image as well, and white water
in path traced films covers it. The case set-up and the grid stay as computed.

## 2D width

A 2D case (one cell across y: control.txt's `B 2 nx 1 nz`) writes its output as a
strip one cell wide. Opened beside 3D cases, as the FNPF and the CFD of a
runtime-coupled FNPF-CFD run (two cases, the folders `fnpf/` and `cfd/`), the
case's *2D width* (*as the 3D cases*, the default) shows it as wide as they are:
its free surface, bed, volume and slices stretched across their y range (exact, as
the 2D solution is the same at every y), and with *2D not under 3D* (on) left out
over their x range, so the CFD shows there and the two do not lie on each other.
*own* shows the strip as written, *given* stretches it from *2D y from* to *2D y
to*. Its solids, geo.dat and porous structures keep their own extent; the case
set-up stays as computed.

A strip one cell wide is edge on in the 2D views from the front, back or a side,
and a thin band in the 3D view. The free surface's and the bed's *Line in side
views [px]* (0, off, by default) draw their outline as a line of that width, dark
blue for the water and dark brown for the bed: the water level and the bed (with a
slide layer or sediment on it) as a section. A 2D strip has the line in the 3D view
too, a 3D surface only in the 2D side views; never from the top, nor in path traced
films.

## Clock

The cases of a session share one timeline. A run coupled to another counts its time
from where it was started: the CFD of a runtime-coupled FNPF-CFD run (ctrl.txt
`B 92 62`, or `B 92 61` from FNPF's files) starts at 0 where FNPF is at `I 241`.
With the case's *Clock* *automatic* (the default) LAGOON puts it on FNPF's clock:
its outputs, time series and free surface lines are shifted by `I 241`, so the
wave FNPF hands over arrives in the CFD at the same moment. Before it starts, a
run on a shifted clock shows its first output, the still water it starts from,
and its geometry (DIVEMesh's solids, porous structures) is there all along.
*own* keeps a run's own times; *shifted* adds *Time shift* seconds to them, for
runs started at different times of the same event. The time series of the case
(gauges, forces) move with it.

## Calculated fields

The case's *Calculated fields* make new variables of the ones REEF3D wrote, as
ParaView's calculator does, one per line or separated by `;`:

```text
nu_rel = eddyv / nu
speed = mag(velocity)
ke = 0.5 * rho * (velocity.x**2 + velocity.y**2 + velocity.z**2)
```

Each is a variable of every output that has what it is made of: *Colour by* lists it,
contour lines and a slice's *Iso-line of* take it, and an *Iso-surface* or
*Iso-volume* of it shows the fluid by it (the water where `nu_rel` is above 100: an
iso-volume of `nu_rel` from 100). A field may use the ones before it. Expressions
use the variables by name (a space as `_`: `vorticity_x`), a vector's components
(`velocity.x`), numbers, `+ - * / **`, comparisons (1 where true, else 0), `and`,
`or`, `not`, the functions `sqrt abs exp log log10 sin cos tan arctan2 mag min max
where clip` and the case's constants from ctrl.txt: `nu`, `rho` (the water, W 2 and
W 1), `nu_air`, `rho_air` (W 4, W 3), `g` (W 22) and `pi`. Nothing else is run. In a
script: `session.set_property(case, "calculated", "nu_rel = eddyv / nu")`.

## Difference of two runs

What does the dike change, the breakwater, a finer grid, the new version? *Add → Difference of
two runs…* takes one open case off another as a map: red where the run is higher, blue where
the reference is, white where they agree. The dialog says what is compared; a case can be
opened from it. The water of both and the reference's case are switched off with it (*Undo*
brings them back). The two runs may have

- **other grids**: the reference is looked up at the run's points;
- **other output times**: it is taken between its two outputs around the time shown (the
  Properties say so; with outputs far apart for the waves, the crests differ by that alone).
  *Reference later by* shifts its clock;
- **another solver**: CFD's free surface is laid over its floor first, so CFD can be compared
  with FNPF, NHFLOW or SFLOW.

*Colour by* chooses among

| | |
| --- | --- |
| `level_diff` | how much higher the water level (or the bed) is, where both runs have water |
| `depth_diff` | of the water depths; dry land counts as 0 m |
| `flooded` | 1 where only the run has water, −1 where only the reference has, 0 where both have |
| `speed_diff`, `velocity_diff` | of the speeds, and of the velocities as arrows |
| `…_diff` | of every other variable both have; `level`, `velocity`, … and `level_ref`, `velocity_ref`, … are the runs' own values |

**Over the whole run** (*When* in the dialog, *Over* in the properties) compares the
[statistics](#statistics-over-time) of both over the time they have in common: `max_depth_diff`,
`velocity_max_diff`, `Hs_diff`, `first_wet_diff` (later or earlier arrival), `flooded` (ever).

The Properties give the difference in numbers at the time shown, every place counting by its
area: mean, rms, highest and lowest with their places, and the areas flooded in both, in the run
alone and in the reference alone. *Save numbers…* writes them for every output as a CSV file.
Nothing is drawn where there is nothing to compare.

To see both runs in one plot, choose the other one under *Compare with* when placing
[gauges or a section](plots.md#gauges-and-sections-after-the-run): it is drawn dashed, with bias
and RMSE for the gauges. *Probe → Over time* on a difference does that by itself.

## Reading values

*Probe* in the view's bar (++p++) lists every value at a point, like ParaView's
point inspection: click on a surface and a small floating window shows the item, the
point (x, y, z), the time and output, and all the arrays of its dataset there, not
only the one it is coloured by (vectors as magnitude and components). A white cross
marks the point; the values follow the time. *Copy* puts them on the clipboard as
tab-separated lines. The window floats over LAGOON, so the 3D view keeps its size
and perspective; move and resize it as you like (it opens at the view's top right
and stays where you put it). Closing it or ++escape++ ends Probe. Drags still turn
the view, and without Probe a click does nothing. *Over time* reads the point from all
outputs and plots it: a [gauge placed after the run](plots.md#gauges-and-sections-after-the-run).

## Slices, iso-surfaces, streamlines

With several cases open, a new slice, iso-surface, iso-volume or streamlines cut
the case of the item selected in the scene tree (else the first case that has a
volume); *Case* in its properties puts it on another case, through the middle of
that case's volume if its plane would miss it. They are made of the data of the
item selected: with a volume, a slice or an iso item selected, of that volume (a
case may have several); with the free surface or the bed selected, an iso-surface
or iso-volume of that surface. *Dataset* in the properties chooses another (slices
and streamlines: the volumes; iso items: the volumes and the surfaces).

Or choose the data as you add the item: *Add → Iso-surface* (iso-volume, free
surface, bed, slice, streamlines) lists *Automatic* (as above) and every output of
the open cases the item can show: an iso-line on SFLOW's bed, an iso-volume of the
NHFLOW volume, the SFLOW free surface beside the NHFLOW one. In the toolbar, the
arrow beside the button opens the same list. In a script:
`session.add_of("iso_surface", "sflow_bed")` (`case=` with several cases open).

On a surface an **iso-surface** is the line where the variable has the *Value*
(eta = 0: the still water line on the free surface; a depth contour on the bed),
coloured as the item says, and an **iso-volume** the part of the surface where the
variable lies between *From* and *To* (the shallows of the bed, the crests of the
waves). In 2D they lie just over their surface.

*Add → Slice* cuts the volume in the middle; set the *Normal* (x, y or z) and the
*Position* in metres; *Grid lines* (dark or white) draws the edges of the cells it
cuts, so the slice shows the grid the solver computed on (on a σ-grid the lines
follow the bed and the free surface). *Water only* shows a slice of a CFD run only
in the water, where the level set phi is 0 or more, cut at the free surface (its
grid lines too); a new slice of a CFD run starts so. *Within* shows a slice only
inside an iso-volume of its case, where that one's variable lies in its range (a
calculated field's too), and follows it as its range changes: a new slice is within
the case's iso-volume when one is shown. *Iso-line of* draws the line where an iso-surface of a variable
crosses the slice, at *Iso-line value*: phi at 0 is the free surface on the slice,
pressure or a velocity component a line of equal value. It is drawn thicker than
contour lines, in its *Iso-line colour* (white, black, red or yellow).

*Without solids* (of the volume, slices, iso-surfaces and iso-volumes) cuts them away
where they lie in the case's solids: DIVEMesh's (control.txt, its STL, a store's),
NHFLOW's direct forcing solids and the floating bodies at the time shown. REEF3D
writes its volume there too, where no water flows (a weir's body, a pier, the blocks
under a beach). The cut follows the solid's faces where the cells' edges enter it; a
corner of a solid inside a cell is cut off it. Porous structures stay: the flow in
the stones is real. On CFD's free surface it also leaves out a sheet lying on a
solid's top and joined to no other water (within the interface band over it):
REEF3D keeps the level set in a solid's cells, and a deck that waves went over has
the water of an earlier wave in it, its zero in the deck or a cell above it.

**Slices along a line.** *Add → Slice along a line…* (also in the menu of the toolbar's *Slice*): click
two or more points on the result seen from above, ++enter++ ends the line. The slice stands upright along
it like a curtain: a river's cross-section, the way through a scour hole, round a pier. *Draw…* beside
*Line* in the properties takes the line up again, to drag, add or remove points; its coordinates can be
typed or pasted too (`x y; x y; ...`, or a row each).

**Slices at an angle.** *Add → Slice at an angle* cuts through the middle of the volume. *Direction* turns
it as seen from above (0° along x, 90° along y), *Lean* tips it from upright (90°: flat), *Through x, y, z*
is a point it goes through and *Position* moves it square to itself. *Normal* turns any slice into one of
these and back.

Both have two more variables to colour by. **Velocity along** is the flow in the slice, in the way the line
was drawn. **Velocity across** is the flow through it, positive to the left of that way, as for
[discharges](plots.md#discharge-and-water-balance-after-the-run). From a LAGOON store an upright slice reads
only the columns beside its line, so it is quick in large runs too; one that leans reads the whole volume.

```python
session.add_slice_along([(7.5, 0.3), (7.5, 7.7)], variable="velocity across")
session.add_slice_at_an_angle(direction=30, lean=45, through=(6, 4, -0.5))
```

*Add → Iso-surface* draws where a variable
has a *Value*. *Add → Iso-volume* (and its button in the toolbar) draws the part of
the volume where a variable lies between *From* and *To*, as a closed body: for a
CFD run it starts with the level set phi from 0 up, the water itself; else the
upper half of the velocity. The free surface, the bed and the volume have *Grid
lines* too: the edges of their cells (the triangles REEF3D writes, two per cell,
without the diagonals), dark or white, drawn just off the surface.
*Add → Streamlines* starts lines on a seed plane (*Seeds on plane*, *Plane at*)
and follows a vector field through the volume, only in the seed plane, or on the
free surface; *Lines* sets about how many. New streamlines start where you are
looking: in the plane of a selected slice, or on a selected free surface.
