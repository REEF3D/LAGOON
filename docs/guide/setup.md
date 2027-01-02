# Case set-up

LAGOON shows a case before it has run: open a folder with DIVEMesh's
`control.txt` and REEF3D's `ctrl.txt` (*File → Open case…*) and you see what they
set up. The same signs can be laid over the results of a run, and drawn as a
paper figure in plan and side view.

## Start a case

With no case open the *Set-up* shows the ways to start one: an **empty case**, one **from a
scenario**, one **on the map**, or a CFD box in the waves of an FNPF case; and *Open a case…* for one
that is there. With a case open, *New* beside the case's name has the same, and so has the *File*
menu.

### An empty case

*Empty case…* asks the solver, the length and width of the domain (width 0: a 2D slice), the water
depth and, if you like, the cell size; CFD the air above the water, too. The rest is worked out. What
you get is still water between walls: it runs as it is, and is yours to build on. The *Guided* tab
opens at the domain; go down its list and add what the case needs, for instance waves (*Waves*,
with `C 11` 6 where they come in and `C 14` 7 for a beach), a bed, structures or a floating body, and
end at *Ready to run?*.

### A case from a scenario

*From a scenario…* starts a case that has its waves or its flow already, from a few values:

- **Wave flume**: regular waves along a flume. It asks the water depth, the wave
  height and period, the length of the test section (in wavelengths), the width
  (0: a 2D slice), and the solver: FNPF (fast, waves that do not break), NHFLOW
  (waves and currents with structures) or CFD (breaking, impacts, detail).
- **Irregular waves**: a sea state, JONSWAP or Pierson-Moskowitz, with its Hs, Tp and
  number of waves; FNPF, NHFLOW or CFD.
- **Solitary wave**: one long wave along a level bed and up a slope (run-up), or along
  a level flume; SFLOW, FNPF, NHFLOW or CFD. FNPF needs a REEF3D later than
  24 December 2026.
- **Waves on a beach**: regular waves that shoal, break and run up a plane slope; the
  kind of breaker and the run-up expected; FNPF, NHFLOW or CFD.
- **Waves on a pile**: a vertical cylinder in regular waves, the force on it beside
  Morison's; NHFLOW, or CFD with a refined box around it.
- **Waves on a breakwater**: a porous rubble mound, with gauges for its reflection and
  transmission; NHFLOW or CFD.
- **Open channel**: a straight channel with a level bed. It asks the discharge, the
  width, the depth at the outflow, the length, the bed roughness ks, and a 2D slice
  or the whole width with its side walls; NHFLOW or CFD.
- **Channel with a pier**, **with a weir**, **with a groyne**: the same channel with a
  round pier (its force, its wake), a broad-crested weir (the level it holds, free or
  drowned) or a groyne from one bank (the contraction, the recirculation); SFLOW,
  NHFLOW or CFD.
- **River reach**: a meandering river in its valley, given as points (`geo.dat`): the
  discharge, the bed's width, the banks, the fall and the bends; it starts at normal
  depth. SFLOW or NHFLOW. For a real river use *Map* and *River corridor*.
- **Dam break**: a column of water let go in a tank, with a block in its way if wanted:
  the quickest first run; SFLOW, NHFLOW or CFD.
- **Decay test of a floating box**: a box lifted (heave) or turned (pitch) in still water
  and let go, for its natural period and damping; FNPF, NHFLOW or CFD.
- **Moored floating box in waves**: a pontoon on soft springs, how it surges, heaves and
  pitches, with gauges for what it reflects and lets through; FNPF, NHFLOW or CFD.
- **Scour around a pier**: a round pier in a sand bed and the hole the flow digs around it
  over some hours; the sand's Shields number and the depth to expect (HEC-18) are said
  before the run; NHFLOW or CFD (in 3D: hours to days).

As the values are typed, *What you get* shows what LAGOON works out: the
wavelength (dispersion relation), the wave theory (linear, Stokes or cnoidal, by
steepness and Ursell number), the zones (generation one wavelength, beach two),
or the mean velocity, the Froude number, the critical depth and the head loss;
then the grid, the time step, the simulated time (the waves across the flume plus
ten periods; three times the water's passage through the channel), the size of
the output and a rough run time. A wave that breaks, too few cells per wavelength
or over the depth, or supercritical flow are said there. *Create* writes
`control.txt` and `ctrl.txt` into the folder, a comment on every line, and opens
the case in the set-up at *Ready to run?*. In a script:

```python
session.new_case_from_scenario("wave_flume", "~/runs/flume", solver="NHFLOW",
                               depth=1.0, height=0.1, period=2.0)
session.new_case_from_scenario("channel_weir", "~/runs/weir", discharge=0.2, height=0.3)
```

A value that does not count with the others (the layers in CFD, the peak enhancement of
a Pierson-Moskowitz spectrum) is not asked. Any of the values can vary in a campaign
(*Campaign…*, [Runs](runs.md)): a river's bed, a breakwater's crest, the seed of a sea.

## A CFD box in FNPF waves

*File → New coupled case…* sets up two models that run together: FNPF makes the waves over the
whole length, and a CFD (or NHFLOW) box takes them from it where the detail is needed
(`B 92 62`).

1. Choose the FNPF case: one that is open, a folder, or a *New flume…* from a scenario. The
   case itself stays as it is; a copy goes into the coupled case.
2. Drag the box in the sketch, or by its ends. FNPF's generation zone and beach are grey: the
   box belongs between them.
3. Everything that says *worked out* can stay: the cell size, the air above the water, the
   zones at the box's ends.
4. *Create* makes one folder with `fnpf/` and `cfd/` in it, checked against each other, and opens
   both. Put the structure into the box in its own set-up; the bed and the structures of the
   FNPF case are in it already.
5. *Run REEF3D* on either of them runs both together, as one card in the Run mode.

| Setting | What it does |
|---|---|
| Width | 0: a 2D box. A wide box in a 2D FNPF case gets the same waves at every y |
| Waves driven at the sides | for a box narrower than the FNPF domain: zones along its sides with FNPF's waves |
| Way back | FNPF follows the CFD inside the box: what a structure reflects goes on into FNPF |
| Box starts at | the box starts at that time of FNPF, with the waves that are there |

Campaigns are of single cases; they do not vary a coupled one yet.

A coupled case made by hand works the same: a folder with one case folder per model, at least
one with `B 92 62` and the others FNPF. The order for REEF3D (`I 246`) is that of its `run.sh`;
without one, the FNPF models come first. *Ready to run?* checks that the models fit: the times
(`N 41`, `I 241`), the water level, whether the box lies in FNPF's domain and clear of its
zones, the feedback box.

```python
from lagoonviz.core.coupling import CouplingSpec

CouplingSpec("~/runs/flume", x_start=8, x_end=20, width=1.2).write("~/runs/pile")
session.open_case("~/runs/pile")  # opens both models
```

## Ready to run?

The Guided tab's last page, *12 Ready to run?*, is the input check of the case as
a page: the steps before a run (save, no errors, DIVEMesh's grid for these
files), what REEF3D or DIVEMesh would stop at, what is likely not meant and what
the run will be. Besides the catalogue's checks it applies LAGOON's rules of
thumb to any case with regular waves or an open channel: cells per wavelength
(FNPF and NHFLOW 20 at least, 40 better; CFD 30 and 60) and, in CFD, over the wave
height (3, better 5), a generation zone of a wavelength, a beach of two, a wave
that breaks, a simulated time too short for the waves to cross the domain or for
the channel to become steady, the Froude number and the cells over the depth.
The command that starts REEF3D in the case folder is beside it, to copy.

## Set-up and results

LAGOON works in one of two modes, switched with the two buttons in the toolbar
(*View → Set-up*, ++ctrl+shift+u++, and *View → Results*, ++ctrl+shift+r++):

- **Set-up**: the input files of the cases. The *Case set-up* items and, once
  DIVEMesh has run, its grid are shown; what the runs wrote is left out (listed
  greyed in the scene) and the timeline rests. Each case with input files gets a
  *Case set-up* item when it has none.
- **Results**: what the runs wrote, as always. The *Case set-up* items are there
  too, switched off: tick one to see where the gauges and zones were. The Set-up
  panel makes way for *Properties* (*View → Set-up* brings it back).

Set-up items keep a check box of their own in each mode, so switching back and
forth shows each mode as you left it. A case that has not run yet opens in the
set-up. The switch is a command like any other: it can be undone, and a script
switches with `session.set_mode("setup")` or `session.set_mode("results")`.

The third button, *2D plots* (++ctrl+shift+d++), puts the figure editor in place
of the 3D view without changing the mode of the session ([2D plots](plots2d.md)).

## Starting a case in a script, on the map

`session.new_case_from_scenario("empty_tank", "~/runs/mine", solver="CFD", length=4.0, depth=0.5)`
makes an empty case in a script, `session.new_case("~/runs/mine")` one with two files that hold a
comment line only.

*File → New case from map…* starts a case at a place on the Earth instead: a
draft with a domain and a background map, which you move and turn on the map, give
a bathymetry from the web and then put in its folder with *Create case…*
([Starting a case on the map](maps.md#starting-a-case-on-the-map)). With no case
open, the *Map* tool of the Set-up panel starts one at Trondheim.

## A case that has not run yet

A case folder without output opens as its set-up:

- the **domain** (B 10 of `control.txt`), its grid (B 1 or B 2) and the kinds of
  its sides (C 11 – C 16): inflow, outflow, wave generation, numerical beach,
  symmetry plane, wall;
- the **still water level** (F 60 of `ctrl.txt`), the **relaxation zones** of wave
  generation and numerical beach (B 96, or B 107 and B 108), the wave direction
  (B 105), focus point (B 81) and wavemakers (X 170 – X 172);
- **gauges** and **probes** (P 50 – P 67, P 88, P 121 – P 148), numbered as in the
  output files, discharge **sections** (P 167, P 168), **force** boxes (P 81) and
  Morison cylinders (P 85);
- floating **bodies** (X 110 – X 164), their centre of gravity (X 23) and
  moorings (X 311, X 312), nets (X 322);
- direct forcing and porous **structures** (A 581 – A 589, B 210 – B 291), and
  other regions (A 276, A 372, F 72, S 74);
- DIVEMesh's **solids** (S), as a structure item, and the **bed**: its topo
  objects (T);
- the points of **`geo.dat`**, as an item of their own (see below).

The vertical scale of the case applies to the set-up as to any other item
([Vertical scale](scene.md#vertical-scale)), and the 2D button draws it flat from
above. A long, flat domain such as a flume is easiest to read from the side
(the 2D view's *side*, ++3++) with a vertical scale.

## The Case set-up item

A case that has run gets the same item when its folder has input files, switched
off: tick it in the scene to see where the gauges and zones were over the results.
`ctrl.txt` may also be the copy REEF3D keeps in `REEF3D_Case`, and without
`control.txt` (or B 10 in it) the domain is the extent of the results. *Add → Case
set-up* adds another one. Each group can be switched off in its properties:

| Property | Shows | Commands |
| --- | --- | --- |
| Domain | the domain's box | B 10 |
| Sides | the kinds of the domain's sides, labelled | C 11 – C 16 |
| Still water | the still water level, a faint plane | F 60 |
| Relaxation zones | wave generation and numerical beach zones | B 96, B 107, B 108 |
| Waves | wave direction, focus point, wavemakers | B 105, B 81, X 170 – X 172 |
| Gauges | wave gauges and the lines of free surface lines, numbered | P 50 – P 58, P 121 – P 147 |
| Probes | point, line and velocity probes, numbered | P 61 – P 67, P 88, P 144 – P 148 |
| Sections | discharge sections and flow files | P 167, P 168, P 230, P 240 |
| Forces | force boxes and Morison cylinders | P 81, P 85 |
| Floating bodies | bodies, centre of gravity, moorings, nets | X 23, X 110 – X 164, X 311 – X 322 |
| Structures | direct forcing and porous structures | A 581 – A 589, B 210 – B 291 |
| Regions | wind areas, prescribed water levels and others | A 276, A 277, A 372, F 72, S 74 |
| Mesh refinement | the boxes given and the tiles REEF3D refines for them, each level in its colour | G 1, G 10, G 11; CFD: G 15, G 16 |
| Solids | outlines of DIVEMesh's solids (off: they are a structure item) | S |
| Bed | DIVEMesh's topo objects | T |
| Labels | the numbers of gauges and probes, the kinds of the sides | |

Commands LAGOON cannot place (an unknown shape, too few values) are listed in the
set-up's notes (`lagoon-setup CASE --describe`).

## The points of geo.dat

A case with a `geo.dat` gets a **geo.dat points** item in the scene, beside
*Case set-up* and *DIVEMesh grid*: every point of the file as DIVEMesh reads it
(scaled with G 12, z turned with G 23), a dot each, coloured by its height
(*Colour by* `elevation` or `depth`, any colour map). Zoom in, in the 2D view from
the top, to see how far apart they lie; *Point size* makes the dots smaller or
larger. Its properties say how many points there are, their **spacing** (the
grid's dx and dy for a regular grid such as the one *Make geo.dat* writes, else
the median distance to the nearest point, for soundings), and their extent and
heights. Like the other set-up items it has a check box of its own in each mode:
on in the set-up, off over the results until ticked. *Make geo.dat* adds it and
draws it again whenever it writes the file.

## The Guided tab

In the set-up the **Set-up** panel takes the left half of the window, the tasks
beside their page, and the 3D view the right half, as the live sketch of the case
(*View → Wide set-up*, ++ctrl+shift+w++, or *Wide* in the panel's top row; on by
default and remembered). The Scene and Properties make way (*View* brings them
back) and return with the results; turned off, the Set-up panel is a side panel
beside *Properties* again.

The **Set-up** panel opens at its **Guided** tab: both input files by task rather
than by key. The settings a new
case uses first are named in plain words with a line of help and their units
(*Side at x start* rather than *Boundary Condition on Surfside 1*); the user guide's
name stays in the tooltip. On the left a
tree - *1 Model*, *2 Domain and grid*, *3 Bed and terrain*, *4 Structures*,
*5 Water and physics*, *6 Boundaries*, *7 Waves*, *8 Initial state*, *9 Modules*,
*10 Output*, *11 Numerics (expert)* -, on the right the selected node's settings
as a form: each with its title in words, its values with their names and
defaults, a choice from its list, and a table for what is given several times
(wave gauges, probes, solids: *Add*, *Remove*). The key it writes stands small
beside it (`B 92`), and *×* takes the line out again (its default applies). The
foot of the page lists the lines the node writes.

- **Level**: *Basic* shows what a first run needs (the solver, the end time, the
  domain and cell size, the waves, the gauges, ...), *Standard* the physics and
  the options most cases change, *Expert* everything, the numerical details too.
  The level is remembered. *Basic* and *Standard* are in plain words throughout, with
  the units and what each value is; *Expert* adds the user guide's own titles.
- **What does not count is left out**: the peak enhancement of a spectrum that has
  none, the directions of a sea without spreading, the settings of the refinement
  without levels (G 1), the period of a solitary wave. The page's foot says how many
  (*4 settings that do not count here left out · show*), their tooltip what each waits
  for. One that is in the file all the same is dimmed, with the reason in its tooltip.
- **The solver** of the case (A 10, in *Model › Solver*) leaves out what it does
  not use: a NHFLOW case shows no CFD turbulence model.
- **Modules that are off** show their switch only: *Wave generation* shows
  *Waves* (B 90) until it is on, *Floating bodies* X 10, *Sediment
  transport* S 10, ...; then their settings follow.
- **Find a setting** searches by words (`wave height`) or by key (`P 51`) and goes
  to its node, the level raised if it is above the one shown.

A line already in a file is always shown, whatever the level or the solver (one
the solver does not use in orange), so nothing in the files is hidden. The tree
counts each node's lines in the files and colours a node whose lines the program
would stumble over. Narrow, the tree stands above the page; wide, beside it, and
each setting's line of help spans the page below it.

The set-up's tools sit in their nodes: *Map* in *Bed and terrain › Map and
bathymetry* (and behind the *Map* button in the panel's top row), *River* in *River corridor*, *Blocks* in *Domain and grid ›
Multi-block and curvilinear grids*, *Porous* and *Solids* in *Structures*, *Sea*
in *Waves › Sea from hindcasts*, *CORAL* in *Modules › CORAL structure*. Where
each key goes is LAGOON's
`catalog/gui_schema.json`, made with `tools/gui_schema.py` (a workbook to review
every key's node, level and solvers); its words and when a setting counts are
`tools/plain_words.txt`, a line for each, made into `catalog/plain.json` by
`tools/plain_words.py`. `ctrl.txt` and `control.txt` stay what REEF3D and DIVEMesh read.

## Editing the input files line by line

The panel's `control.txt` (DIVEMesh) and `ctrl.txt` (REEF3D) tabs edit the files
line by line. Each lists the commands of its file by section (*B · Boundary*,
*P · Printer*, ...); a command given several times (gauges, solids) has a line
for each, numbered as in the output files.

- **Select** a command to see its values, ready to change, with what the user
  guide says about it: its default, which REEF3D modules use it, whether it may be
  given several times. Its signs light up in the 3D view (yellow), so a gauge or a
  zone can be checked where it is. Choices (C 11 – C 16, A 10, ...) are picked
  from a list.
- **Add** finds any command of the program by its number (`P 61`) or by words
  (`wave gauge`, `relaxation`); it is added with its default values, after the
  other commands of its letter. *Add another* adds one more line of a command
  that may be given several times.
- **Remove** (or *Delete* / *Backspace* in the list) takes the selected line out;
  *Return* or a double click on a line goes to its first value.
- **Text** edits the whole file as text (*Apply text*). What is typed is kept until
  it is applied, also when something else changes the case meanwhile, and leaving
  *Text* applies it.

A value REEF3D or DIVEMesh could not read is not written: no number, `nan` or
`inf`, a decimal comma, a decimal where a whole number is asked. The field is
framed in red with why, and the panel says it.

Commands the program would stumble over are marked: red for what stops it or is
misread (a missing value, text with a capital letter and no `//`), orange for what
it ignores (an unknown command, one given twice, one the module does not use).
The selected line's form says why, the list's foot counts them (*2 errors, 1
warning*), and *Next problem* goes from one to the next. Text that is no command
but would be read as one is listed under *Not a command*, where *Remove* takes it
out.

Every change is an undo step and a line of the session's script
(`session.set_input("ctrl.txt", "P 51", [3.0, 2.5], occurrence=1)`), and the 3D
view follows at once. The files themselves are written with *Save* (or *File →
Save input files*); a tab with edits not saved yet has a `*`, and LAGOON asks
before closing. Comments, blank lines and the order of the file are kept: only
the lines that changed are rewritten.

## Porous structures

The *Porous* tool (Guided tab, *Structures › Porous structures*) holds the porous structures of a case (VRANS:
breakwaters, rubble mounds, porous cylinders), as the `ctrl.txt` lines that make
them:

| Module | Structures | Material |
| --- | --- | --- |
| CFD | box (B 270), vertical cylinder (B 274), wedge along x (B 281) or y (B 282), plate along x (B 291) | on each line: n, d50, α, β |
| NHFLOW | box (B 210), cylinder along y (B 212), vertical cylinder (B 213), sphere (B 215), wedge along x (B 217) or y (B 218) | one for all: B 201 n d50 α β |

- **Add** puts the kind chosen in the middle of the domain (in a 2D case across
  it), from the bed to the still water level (F 60), of rubble: n = 0.4, d50 =
  0.05 m, α = 500, β = 2.0. For NHFLOW, B 201 comes with the first structure.
- **Draw** drags its plan in the 2D top view of the 3D view (Esc stops): a box or
  wedge over the area, the largest cylinder or sphere in it, snapped to the cells
  (B 1). It reaches from the bed to the still water.
- **Select** one to see its shape and material, ready to change; it lights up in
  the 3D view. **Remove** takes it out.

A wedge's top runs from its first height at its start to its second at its end,
its base at the lower of the two (a slope rising along x: z start at the bed,
z end at the crest). A plate is a band of the thickness given above that line.
n is the porosity, d50 the mean stone diameter, α and β the linear and nonlinear
resistance coefficients of the Forchheimer terms. SFLOW and FNPF have no porous
structures. Each change is an undo step, saved with the input files; in a script:
`session.add_structure("B 270", [30, 40, 0, 1, 0, 0.6, 0.4, 0.05, 500, 2])` (no
values: the default place and material).

## Solids

The *Solids* tool (*Structures › Solids*) works the same way for solids:

| Module | Solids | File |
| --- | --- | --- |
| every module (DIVEMesh) | box (S 10), vertical cylinder over the whole height (S 33), cylinder along y across the domain (S 32), sphere (S 51), wedge along x (S 61) or y (S 62) | `control.txt` |
| NHFLOW (direct forcing) | box (A 581), cylinder along y (A 583), vertical cylinder (A 584), sphere (A 586), wedge along x (A 587) or y (A 588) | `ctrl.txt` |

*Add* and *Draw* make a solid from the bed to the domain's top (for NHFLOW, whose
domain ends at the still water, up to half the water depth above it). DIVEMesh's
solids are meshed by *Run DIVEMesh*; NHFLOW takes them as A 580 says (0: they raise
the bed, 1: immersed). In a script: `session.add_structure("S 33", [12.0, 2.5, 0.4])`.

## Build a solid

*Structures › Build a solid* makes a structure, or the hull of a floating body, from parts: a weir
with its piers, a quay with a recess, a caisson with chambers. The page goes from top to bottom:

1. **Build**: *structures that stand still*, or *a floating body*. NHFLOW also asks how it uses the
   structures: as walls in the grid, immersed (no DIVEMesh run needed), or as porous rock.
2. **Add a part…** shows the shapes and whole structures as pictures. *Place it* puts it where there
   is room, beside what is there; *Draw it in the view* lets you drag its area, or click the points
   of an outline or a line, seen from above. From the second part on you choose whether it is
   **added** to the solid or **cut out** of it; a hole goes through the part that is selected.
   *Import STL…* takes a closed surface from another program, ASCII or binary.
3. **The list** has the parts in the order they are put together. The one you select lights up in the
   3D view, and its **numbers** are below the list: change one, and the solid is made again. *Turn,
   move or repeat it* opens more of them.
4. The line at the bottom says how large the whole is, and the button beside it what is left to do:
   *Put it in the grid* runs DIVEMesh, *Let it float…* leads to the settings of the floating body.

What makes no solid (a radius of 0, an outline that crosses itself) is said in red above the numbers
and not made. Every other change is an undo step. An installation of LAGOON from before December 2026
lacks a package the page needs, `manifold3d`: it says so and installs it when you ask.

A part can be one of these:

| Part | Its values |
| --- | --- |
| Box, wedge along x or y | where it starts and ends |
| Cylinder, cone | upright: centre, heights, radii |
| Pipe or brace | round, between any two points |
| Sphere | centre, radius |
| Outline, pulled up | any plan, corner by corner, between two heights |
| Profile along a line | a cross-section (across the line, height) along a line in plan: a dike, a weir |
| STL file | a closed surface from another program (*Import STL…*) |

Whole structures, each one part with its own numbers:

| Structure | What it is |
| --- | --- |
| Ogee weir with piers | the standard crest (WES, vertical face, deep approach: arcs of 0.04, 0.2 and 0.5 design heads, then x^1.85 = 2 H^0.85 y), a slope, a rounded toe; piers with a round, pointed or square nose in equal openings |
| Lock chamber | walls, floor, an upper and a lower head with their sills, gates closed if wanted |
| Embankment with culvert | round or box barrels with a level at each end, headwalls or cut to the slope |
| Caisson | on a mound; solid, or with cells open at the top, slots in the front wall, a parapet |
| Monopile with scour protection | a pile, with a cone if the top is narrower, and a round layer of rock |
| Bridge piers with deck | piers in equal openings, turned if the flow comes askew; footings, abutments, a deck |
| Stepped spillway | the ogee weir's crest and whole steps with their edges on the slope; side walls |
| Piano key weir | type A: units of an inlet key, two walls and two halves of outlet keys on a base, with overhangs Bo and Bi, Wi / Wo, Ts and a parapet R |
| Fish pass, vertical slot | pools on a slope between long and short baffles, in proportion to the slot (design T1 of Puertas et al. 2004) |
| Broad-crested weir or sill | a level crest, ramps or upright faces, a rounded upstream edge |
| Rubble mound breakwater | crest, slopes, a berm, a toe, round heads; porous when NHFLOW reads it (B 230) |
| Semi-submersible | columns on pontoons, heave plates, braces; it begins in the proportions of the VolturnUS-S; build it as *a floating body* |
| Jacket | leaning legs, X-braces in bays that keep their angle, level braces |
| Tetrapods | one, or a regular pattern on a slope; each 0.28 H³ |
| Simple hull | a ship from length, beam, draught, freeboard, CB and CM, bow and stern alike (CB 0.4444 and CM 0.6667: Wigley's hull); build it as *a floating body* |

They begin with sizes that go with the domain and the still water (F 60). The water runs
along x, waves come from the x start side; *turn* them for another direction. **Take
apart** makes ordinary parts of one, to change each by itself (not a hull).

The parts are joined to one closed surface. This matters: DIVEMesh and REEF3D find the
inside of an STL by counting how often a ray meets its surface, so where two parts of one
file overlap, the count is even and the overlap is **water**.

| Solid | Read by |
| --- | --- |
| `solid.stl` | DIVEMesh (S 1) for every module; for NHFLOW also as direct forcing (A 590) or a porous body (B 230) |
| `floating.stl`, `floating-1.stl`, ... | the hulls of the floating bodies (X 180); switch the bodies on with X 10 |

The STL is written at once, in ASCII as REEF3D needs it, with the command that reads it as
one undo step; the parts are kept in `solids.json` in the case folder. It is in the
coordinates of the case, so what would scale, move or turn it again (S 4, S 7, S 8, A 591 –
A 593, X 181 – X 183) is taken out. With DIVEMesh, *Run DIVEMesh* meshes it. An STL that is in
the folder already is not written over: *Go on from this file* makes it the
first part. In a script:

```python
session.add_solid_part("box", {"x1": 4, "x2": 6, "y1": 3, "y2": 5, "z1": 0, "z2": 1})
session.add_solid_part("cylinder", {"x": 5, "y": 4, "z1": 0.5, "z2": 3, "r": 0.5})
session.add_solid_part("pipe", {"x1": 3, "y1": 4, "z1": 0.4, "x2": 7, "y2": 4, "z2": 0.4,
                                "r1": 0.2, "r2": 0.2}, "subtract")
session.change_solid_part(1, values={"r": 0.6}, turn=(0, 0, 10))

session.add_solid_part("hull", file="floating.stl")     # of usual size
session.change_solid_part(0, file="floating.stl", values={"long": 60, "cb": 0.85})
```

*Check* and *Ready to run?* look at every STL a run reads, wherever it was made: edges that
are open, parts that overlap, walls thinner than two cells.

## Weirs, gates, culverts and pumps

*Structures › Weirs, gates, culverts and pumps* writes the hydraulic structures of
REEF3D::SFLOW (`structures.dat`, read with A 238 1):

| Structure | Laid as | Needs | May have |
| --- | --- | --- | --- |
| Weir, dam or embankment | a line across the flow | crest level, or one per point of the line | discharge coefficient, breach |
| Gate | a line | sill level, opening (a number or a file `t a`) | clear width, top, control by a water level |
| Bridge | a line | deck: low chord and top | piers, pier loss |
| Culvert | inlet and outlet | pipe or box | barrels, length, Manning's n, entrance loss, flap gate |
| Pump, turbine or intake | intake and outlet | capacity (a number or a file `t q`) | start and stop levels |

- **Draw** traces it in the 2D top view of the 3D view: two points or more for a line,
  two for a culvert or a pump; Enter or a double click ends it. **Add** puts one in the
  middle of the domain.
- Levels come from the case: a crest at the still water (F 60), a sill and a culvert's
  ends at the bed of `geo.dat`, a deck 1 m above the water.
- The form shows the lines of the one selected; **Add a line** has the others. A dam
  that breaches: *Breach at*, when it starts (a time or a water level), *Lowest level of
  the breach*, and how it grows (to a width in a time, or by erosion).
- **Draw again** lays it anew; its values stay.

Structures need SFLOW's semi-implicit step: A 210 11 and A 220 0 are set with the first
one. They do not work with mesh refinement, multi-block or curvilinear grids, sediment
or a device (N 60); *Check* says so before the run.

*Vegetation* in the same way lists patches of plants (`vegetation.dat`, A 239, SFLOW and
NHFLOW): the area drawn point by point or a box, height, stem diameter, density and drag
coefficient. *Modules › Water quality and mud* lists what the water carries
(`transport.dat`, A 245, SFLOW): substances with decay and settling, temperature, oxygen,
bacteria, mud and the mud of the bed.

These files are written at once, with their command in `ctrl.txt` as one undo step;
comments and lines written by hand stay. In a script:

```python
from lagoonviz.core import block_files as bf

file = session.block_file("structures.dat") or bf.BlockFile("structures.dat")
file.add("weir", "dam", line=[400, 0, 400, 250], crest=[12.5])
session.set_block_file("structures.dat", file)
```

## Subgrid bathymetry

*Bed and terrain › Subgrid bathymetry* makes `subgrid-topo.asc` from `geo.dat` and
switches it on (A 237): SFLOW's semi-implicit step then takes the volume of a cell and the
flow area of a face from this raster, so narrow channels and dikes count on a coarse grid.
`geo.dat` must be finer than the grid: choose *finest the data has* in the Map tool. In a
script: `session.make_subgrid(2.0)`.

## Mesh refinement

*Domain and grid › Mesh refinement* refines the grid where it is needed, for SFLOW,
FNPF, NHFLOW, SEASTATE and CFD alike:

- **Levels** (G 1): how many times the cells are halved.
- **Add box** puts a box in the middle of the domain, **Draw box** drags its plan in the
  2D top view of the 3D view (Esc stops). The box is refined to the finest level: G 10
  over the whole depth; in CFD G 15 with its heights, with waves a band around the
  still water. Its values are in the rows below. G 11 keeps a box coarse (not in CFD);
  G 16 refines a box up to a level of its own (CFD).
- **The table** lists the levels as REEF3D will lay them out: their cell size, how many
  columns (cells in CFD) each has, and how many a grid as fine everywhere would take.

REEF3D refines whole tiles of G 4 cells, keeps some cells of every level around the next
finer one, and refines nothing next to an in- or outflow side and, but for CFD, in a
relaxation zone. LAGOON does the same before the run, so the 3D view, the sketch and the
table show the refined region itself, not only the boxes (dashed). What the run flags by
itself (a floating body G 12, the free surface G 20 – G 24, solids G 25, ...) is named, not
counted; on several processes REEF3D may add a few tiles where the edge of a level would
lie on the edge between two of them. A stretched grid (B 101 – B 103) is laid out exactly
once DIVEMesh has run; a grid of several blocks is not.

*Check* and *Ready to run?* warn of boxes the solver does not read (G 10 in CFD, G 15 in
the others), boxes that refine nothing (outside the domain, in a relaxation zone, too
close to an open side) and settings with which CFD runs without refinement (N 40, F 40,
...). In a script: `session.add_refinement_box([10, 14, 0, 2])`, in CFD with zs and ze and,
for a level of its own, `level=1`.

## Structures for REEF3D::CORAL

The *CORAL* tool (Guided tab, *Modules › CORAL structure (coral.txt)*) makes the
`coral.txt` that REEF3D::CORAL reads (Z 40 1): a wind turbine on a monopile,
described by what is known about it instead of written line by line (some 300
lines for a reference turbine).

- **New › Wind turbine on a monopile** puts a 3.6 MW-class turbine on a 6 m pile in the middle of the
  domain, in the case's water: the still water F 60, the depth down to the
  domain's bottom, CORAL's end at REEF3D's (N 41), a 2D case's loads in its plane.
- **Import** takes a reference turbine from its OpenFAST files (the `.fst`:
  ElastoDyn's tower table and RNA, SubDyn's pile, steel and transition piece) or
  its windIO file (the tower's and the pile's diameters and walls; windIO has no
  nacelle mass, so the RNA stays). The pile is extended down to the case's seabed
  when it ends above it.
- **A jacket from OpenFAST.** When SubDyn's structure has several reaction joints
  (or members out of one line), Import makes a *Wind turbine on a jacket* given
  member by member: each circular SubDyn member between its joints with NDiv
  elements (Timoshenko tubes), clamped at the reaction joints, the interface joints
  on the transition piece (ElastoDyn's platform mass and inertia, SubDyn's masses
  there), SubDyn's Craig-Bampton modes as CORAL's superelement. From HydroDyn: the
  simple Cd and Ca (with and without marine growth), the marine growth (the
  members are cut where it starts and ends; its thickness widens the Morison
  diameter, its mass goes into the section) and the water in filled members (its
  mass, below the fill's surface). HydroDyn's conventions come along: the waves'
  pressure on the members' end faces (AxCp; *Waves' pressure on the end faces*), the
  loads only up to the still water level (SeaState's WaveStMod 0; *Loads up to the
  still water level*) and no buoyancy on members that reach into the seabed, as the
  grouted pile stubs (*Buoyancy of members in the soil* off); with them CORAL's
  vertical wave load on the OC4 jacket follows OpenFAST's (correlation 0.998, CORAL
  validation 59). The members stay as imported when the case's
  seabed differs (a warning). The joints' sensors go to every brace end on a chord:
  a node where a thicker member goes straight through; Efthymiou's SCFs then use
  each joint's own tubes, its angle and the chord's length between the next nodes
  where other members meet it. CORAL's validation 59 checks this jacket against
  SubDyn, ANSYS and OpenFAST.
- **The rotor.** From OpenFAST the RNA comes as its parts: the nacelle with the yaw
  bearing, the hub, the blades (their mass from ElastoDyn's blade file), and the
  rotor's aerodynamics (AeroDyn's blade file and polars, the tower's diameters) and
  controller (ServoDyn's DISCON: the rated power and speed, the generator's
  efficiency, the torque law's K, ROSCO's pitch gains). *Rotor* chooses
  **parked** (one rigid body), **idling** (blades feathered at 90°, no generator
  torque) or **operating** (the controller's torque and pitch), with the wind at
  the hub and its shear. In the wind the tower takes its drag (*Tower drag Cd*,
  CORAL's `wind_drag` on the tower's diameters; from OpenFAST AeroDyn's TwrCd, 0
  with TwrAero off). AeroDyn's blade element momentum options come along: BEM_Mod 1
  takes the skew correction without the tip loss, AIDrag off leaves the drag out of
  the induction, Skew_Mod 0 no skewed wake (*Skewed wake*, *Skew correction × tip
  loss*, *Drag in the induction*). The rotor's files are copied into the case's
  `coral_files` folder with coral.txt (one undo step). A tip-speed limited rotor
  (IEA 15 and 22 MW) takes K = 0.82 P/Ω³, below DISCON's, so that CORAL's torque
  law reaches the rated power at the rated speed.
- The form: the pile's axis in the case and the water depth; the pile and the
  tower as stations from the bottom up (height, diameter, wall in mm; a tower from
  ElastoDyn as mass per metre and stiffness); the transition piece; the foundation
  (clamped at the seabed, linear springs, or API's p-y, t-z and Q-z curves of sand
  or clay along the embedded pile); the RNA (mass, centre of mass from the tower's
  top, inertia; or its parts and the rotor); the steel and the outfitting factor; the wave
  loads (Morison, Rainey or Kristiansen-Faltinsen, Cd, Ca, the water inside the
  pile, slamming of breaking waves; the buoyancy on the pile's wall, so none on a
  pile standing in the soil, as HydroDyn, or Archimedes' upwards); the waves (from the REEF3D case or CORAL's
  own regular or JONSWAP waves), the damping in the first mode, the time step.
- **Estimate** (always shown): the masses and the first fore-aft frequencies from
  a beam model of the same structure, with the water that moves with the pile and
  the softening by gravity; within a few percent of CORAL's.
- **Check with CORAL** runs the standalone CORAL (`bin/CORAL`, `make coral` in
  REEF3D's source; or `LAGOON_CORAL`) on the model in still water: its static
  equilibrium and first modes beside the estimate.

**Other structures.** *New* offers, besides the turbine on a monopile:

| Kind | What the form holds | From files |
| --- | --- | --- |
| Floating wind turbine | the platform (mass, centre of mass, inertia; its hydrodynamics from WAMIT's files, CORAL's database or CORAL's panel solver; displaced volume, quadratic drag and linear damping per mode); the mooring lines (quasi-static or dynamic; one line type; each line from its anchor to its fairlead with its length); the tower, RNA and rotor as for the monopile (the controller with the floating compensation) | OpenFAST's `.fst` without SubDyn: ElastoDyn's platform, HydroDyn's PotFile, PtfmVol0, AddBQuad and AddBLin, MoorDyn's lines (the IEA 15 MW on the VolturnUS-S) |
| Wind turbine on a jacket | legs (three or more) from their footprint to their top, the bays' levels, X braces, tubes of legs and braces, the transition piece, Morison's Cd and Ca; the jacket as frame members or one superelement; or any jacket member by member, imported | OpenFAST's `.fst` with a SubDyn jacket (several reaction joints): SubDyn's members, NDiv and Craig-Bampton modes, ElastoDyn's platform as the transition piece, HydroDyn's coefficients, marine growth and filled members (the NREL 5 MW on the OC4 jacket) |
| Wave energy converter | a point absorber: the float (diameter, draft, mass from its displacement and the tether's pretension), its hydrodynamics from CORAL's panel solver (the float itself) or a database, heave only or free, the PTO (damper and spring, or tuned passive or reactive to a period, a force limit), the tether | — |
| Moored boats | hull types (each one's database from the panel solver, size, mass, inertia, roll damping), the boats in their berths (x, y, heading), the ropes from the boat to a pile or a floating pontoon cleat; EA, slack, damping, breaking load | the Schilksee tables `berths.csv` and `hulls.csv` with the hulls' databases |

**Long-term fatigue from a scatter diagram.** A turbine of the builder (on a
monopile, on a jacket or floating) has a *Long-term fatigue* group: the case's
scatter diagram of sea states (`coral_scatter.csv`: Hs, Tp, the direction the
waves travel in the model's frame, the mean wind at the hub, the probability),
filled by hand, imported from a table (Hs and Tp with a probability or the hours
per year; the direction, the wind and JONSWAP's gamma when given), or binned from
the hindcast at the turbine (*From the hindcast*: NORA3 or ERA5 as *Sea from
hindcasts*, the years, the bins of Hs and Tp and the direction sectors; the wind
from 10 m to the hub by the rotor's shear). *Run the sea states* runs CORAL in each
(its own JONSWAP sea and steady wind, standalone; the rotor operating between
cut-in and cut-out and idling outside, when it is modelled) in the case's
`CORAL_longterm` folder, several at once in the background; *Stop* ends them and
a later run goes on where it stopped. *Write the runs only* writes the folders
and `run_all.sh` for a cluster, *Evaluate* reads what there is. The hot spots:
the tower base and a monopile at the mudline as girth welds (a tower imported
from OpenFAST, a table of mass and stiffness, gets the wall of the tube of its
diameter whose second moment of area is EI/E, said with the results; the nominal stress
N/A + M/W at 16 points around the tube times the weld's SCF; the D curve in air
and in seawater with cathodic protection, with the thickness correction) and a
jacket's joints (below). Each sea state's damage per second, weighted by its
probability, adds up to the damage per year; the life is 1/(DFF D_year). The
results list the worst places with their life and the sea states that cause most
of it. A lumped RNA has no aerodynamic damping: model the rotor (an OpenFAST
import) for the operating loads. *Start settled* (on by default) begins each run
with CORAL's static equilibrium (`static`; with an operating rotor `static thrust`,
which holds the rotor and puts its mean thrust on the structure; CORAL patch 0179),
so 30 s of transient do instead of 100 s: on the NREL 5 MW on the OC4 jacket at
12 m/s, the tower base's damage counted from 30 s is 4 % above the count from
100 s when the run starts settled, 82 % above when it does not (from 20 s: 12 %
against 16 times). Switching it off sets the transient back to 100 s.

**The joints' fatigue of a jacket.** With *Section forces at the braces' ends*
on, coral.txt has a `member_sensor` at both ends of every brace (CORAL patch 0171:
the section forces N, Vy, Vz, T, My, Mz in the brace's axes). After a run,
*Fatigue from a run* reads CORAL's output (`REEF3D_CORAL/<name>.dat`) and, per
joint, splits the brace's moment into in-plane and out-of-plane bending (the plane
of brace and leg), makes the hot-spot stresses at the eight points around the
intersection with the chord side's and the brace side's SCFs (DNVGL-RP-C203 eq.
3.3.1), counts them by rainflow (ASTM E1049) and sums the damage on the chosen S-N
curve (DNVGL-RP-C203 2016: T or D, in air or in seawater with cathodic
protection, the thickness correction for walls over 16 mm). The panel lists the
worst hot spots with their damage, the damage per year of that sea state and the
damage-equivalent stress range; `session.coral_fatigue()` returns all of them.
The SCFs are by default Efthymiou's (DNV-RP-C203 2005, App. B: T/Y, X and K gap
joints) from each joint's geometry: beta, tau, gamma, the brace's angle to the leg,
the gap to the other brace at that node, alpha = 2L/D with the chord length L (by
default the distance between the neighbouring nodes on the leg) and the chord-end
fixity C (typically 0.7). At every time of the run the brace's axial force is
classified as the RP's Figure B-1 does: the part balanced by the other brace on the
same side of the leg is K, by braces on the other side X, the rest Y; the axial
SCFs are mixed by those fractions. The panel shows the worst joints' fractions and
SCFs, and the parameters outside the equations' validity (the equations are used as
they are). *SCFs: Given* takes the same SCFs for every joint instead (from a model
of the joint, say). Frame members (*Superelement
modes* 0) and a superelement give the same joints' damage: CORAL adds to a
superelement's member forces the static response of the modes it leaves out (patch
0173), so 10 modes are within 2 % of frame members of the same mesh, at about half
the run time. Without that patch a superelement misses the braces' bending under
their own wave loads (the joints' damage 0.5 - 1.1 of the frame's with 10 modes).

Their waves come from the REEF3D case (the excitation of a floater, a float or a
boat sampled at it: `excitation fluid`) or are CORAL's own. The files a model
names elsewhere (WAMIT's files, polars, databases) are copied into the case's
`coral_files` folder with coral.txt. *Check with CORAL* gives the static
equilibrium and the modes of every kind.

Each change writes `coral.txt` at once (one undo step); Z 40 1 goes into
`ctrl.txt` with the other edits (*Save*). The file keeps the description on its
second line, so LAGOON reads it back; changes made to it by hand are lost when the
tool saves again. The structure is drawn in the 3D view with the case set-up
(*Structures*).

    model = session.coral_default()          # or importers.import_turbine(".fst")
    model.rna.mass = 500e3
    session.set_coral_model(model)           # coral.txt, Z 40 1; one undo step
    session.check_coral().modes[0].frequency

**Any structure, part by part.** Any other `coral.txt` (written by hand, or a
template's after *Edit as parts*, which is one way) opens as its parts: a tree of
its items by category (run and waves; bodies and joints; beams and soil; hydro and
moorings; wind and rotor; lines the catalog does not know, kept as they are) and a
form for the item chosen, which lights up in the 3D view. The form has the name
(renaming a body, member, section, ... changes every reference to it, a member's
nodes `<member>:<k>` and a rotor's bodies too), the variant (`waves regular` or
`jonswap`, `section tube` or by its stiffnesses, ...), the words at fixed places
(a joint's kind and bodies), every option of the catalog of 66 of CORAL's keywords
(references as lists of the model's names; an empty field removes the option;
`*` marks the required ones), *More* (the words the catalog does not know, kept in
the line), the whole line *As text*, and REEF3D's description of the keyword
(*Description*). *Add* makes an item of any keyword from a template, after the last
of its category; *Duplicate*, *Remove*, *Up* and *Down* do the rest. Only the
items that change are written anew: comments, blank lines, continuations and the
order of the rest stay as they were. The tree marks the items with problems
(a body, section or line type that is not defined, a required option missing, a
word that should be a number, a name CORAL would take for a key of the line, a word
that is none of the keyword's: most likely a typo). The page also says how the parts
fit the case around them (see [Checking the input](#checking-the-input)).
CORAL itself reads the model after each change while that is quick (*CORAL reads
it*: `CORAL coral.txt check`, REEF3D patch 0175, which builds the model without
running it or the panel solver): the part it does not take is marked with its
message. The large keywords have their options in groups that open and close:
a database's radiation, panel solver, drift and excitation from the fluid; a
PTO's losses, control, hydraulics and generator; a rotor's drivetrain, start,
aerodynamics and pitch bearings. The meshes coral.txt names are drawn: a body's
STL (`shape`), the panel meshes of a database, of `resistance` and `seakeeping`
(their files, .stl, .gdf or .dat, or CORAL's sphere, cylinder, box and Wigley
hull), the meshes of `fk` and `hull_slam`, and shells as their outline. Everything is
drawn where the run starts: at `fluid_coupling origin` (without it CORAL's frame is
REEF3D's), what hangs on a body with its `offset`. The hulls REEF3D reads for its
floating bodies (X 180 1: `floating.stl`, `floating-1.stl` ..., placed by X 181 - X 183)
are drawn too, so it shows whether a body of coral.txt sits in its hull. *Check with CORAL* runs it standalone
(without the coupling, the waves and the wind) for its static equilibrium and
modes. *New ›
Any structure, part by part* starts from an example (a floating cylinder on three
mooring lines, in REEF3D's waves); a model that takes REEF3D's fluid
(`fluid_coupling`, `fluid_kinematics`, `fluid_body`, `fluid_member`, `excitation
fluid`) switches Z 40 1 on.

    parts = session.coral_model()            # lagoonviz.core.coral.parts.Parts
    i = next(i for i, it in enumerate(parts.items()) if it.name == "buoy")
    parts = parts.with_option(i, "mass", ["2.0e5"]).renamed(i, "float")
    session.set_coral_model(parts)

## A river corridor

The *River* tool (Guided tab, *Bed and terrain › River corridor*) lays a river corridor: two banks shaped by points you drag,
and the curvilinear grid between them that REEF3D's SFLOW and NHFLOW read with
`G 50 2` (`curvgrid.dat`).

- **Start** lays a straight corridor along the domain (a tenth in from each side
  across), **Draw** one over an area you drag in the 2D top view; it flows along the
  area's longer side, with 12 points on each bank.
- **Follow thalweg** (with geo.dat) lays the corridor along the river in the bed:
  the thalweg, the path along the deepest channel, from the deepest point of the
  inflow side (C 1x = 1) to the deepest of the outflow side (C 1x = 2; without
  them, from end to end of the domain's longer axis), smoothed. Its banks lie where
  the water reaches across it (*Water level*: F 60 by default; without F 60, 0 when
the bed's heights reach below and above 0 - a coast, an estuary - else halfway up
the banks) plus the *Margin*, never more than 2.5 times the river's usual half
width from the thalweg (a marsh or a harbour basin does not widen it),
  smoothed along the river, with *Points per bank* points to drag afterwards. The
  bed of its grid comes from geo.dat.
- **Draw the river** (before there is a bed: a new case started on the map): click
  the river in the 2D top view over the map as a line, point by point from upstream;
  click the last point again (a double click) or press Enter to end, Backspace
  takes the last point back, Esc stops, and dragging away from the points pans the
  view as always. The line is drawn in yellow, "upstream" at its start, and kept in
  `river.json`. **Continue drawing** takes it up again: a click adds a point at the
  downstream end, a click on a segment puts a point into it, a point is dragged to
  move it, and a right click (or Alt + click) on a point removes it.
  **Domain and geo.dat** sets the domain (B 10's x and y) around the river, a
  *River width* beyond its line and on DIVEMesh's cells, and makes geo.dat there
  with the Map tab's source (downloaded, or the file chosen there). **Create
  river** then makes the corridor along the line, *River width* wide, and its grid
  (20 sweeps of smoothing); with geo.dat it follows the river in the bed, as *Fit
  to the bed* does (the *Margin*, *Water level* and *Points per bank* below). Draw
  or continue the river again and *Create river* makes the corridor anew.
- **Fit to the bed** (with geo.dat) makes the corridor as it is - created along the
  river, laid over an area or dragged - follow the river in the bed: the thalweg within the
  corridor, from the deepest point of its upstream end to the deepest of its
  downstream end, the banks where the water reaches (*Water level*) plus the
  *Margin*, at most half as far again as the corridor was wide. Its points per bank,
  curve and grid's cells stay; the bed of its grid comes from geo.dat.
- **Carve channel** (with geo.dat and the corridor): terrain models made from above
  (Copernicus GLO-30, the land of most national models) see a river's water, not
  its bed, so in geo.dat the river is a flat strip at the water level. Carving cuts
  the channel under it: at each cross-section along the corridor the mean depth
  Manning's formula gives for the *Discharge* over the water's width,
  h = (n Q / (W S^1/2))^3/5, with *Manning's n* (0.025 smooth and sandy, 0.035 a
  natural river, 0.05 rough) and the water surface's slope along the river;
  *Parabolic* (1.5 h in the middle) or *Trapezoid*. Only the water (within 1 m of
  its level) is lowered, never the land of the margin. Carving again starts from
  the geo.dat before (kept as `LAGOON_geo-uncarved.dat`); **Undo carving** puts it
  back. A survey of the bed, where there is one, is better: an overlay in the Map
  tab. In a script `session.carve_river(discharge, manning=..., shape=...)`.
- **Drag points** (on after Start, Draw, Fit to the bed and Follow thalweg): press on a point of a bank in the 2D
  top view and drag it; the bank follows at once, drawn over everything while you
  drag. Pressing anywhere else pans the view as always; Esc stops. Each point moved
  is an undo step.
- **Points per bank** (4 – 60) spaces that many points along the banks as they are
  now: more for a winding river, fewer for a calm one.
- **Curve**: *through the points* (a centripetal Catmull-Rom spline: the bank passes
  every point, without loops or overshoot between close points) or *smooth* (a
  clamped cubic B-spline the points pull on; it passes the first and the last).
  The banks and their points are drawn in yellow.
- **Reverse flow** swaps upstream and downstream. The bank on the left looking
  downstream is the *left* bank; "upstream" is written at the corridor's start.

The grid has *Cells along* x *Cells across* cells, its nodes on straight
cross-sections between the banks. *Cross-sections*: **square to the river** (from
points spaced equally along the line halfway between the banks, straight across it
to both banks; where they would cross on the inside of a tight bend they are spaced
evenly there), or **equal lengths** along both banks, paired (skewed in bends where
one bank is longer). Along the banks, square cross-sections are evened out so that no cell is much
shorter or longer than its neighbour (at most 1.2 times) or than an even one (0.6
to 1.6 times): across the river where the banks allow, never squeezed or
stretched. A corridor along the thalweg starts so; **Tidy the grid** (under
*Follow thalweg*) makes the grid nice again after points were dragged: these
cross-sections and a little smoothing (20 sweeps). While there is a corridor, the
set-up draws its grid only (not curvgrid.dat's as well); the River tab says when
curvgrid.dat is another grid (*Make grid* writes this one). *Smoothing* runs
that many sweeps of Winslow's elliptic grid equations over the inner nodes (the
banks and the two ends stay): smoother, more even cells in bends. The set-up draws
the grid as it changes, and the tab says how large its cells are, their smallest
angle and whether any fold (REEF3D stops on a folded cell: move the points, use
fewer cells along or more smoothing). The bed (zb at the nodes) slopes down from the
upstream end (*Bed at upstream end*, *Bed slope* in m/m), or comes from geo.dat's
points.

**Make grid** writes `curvgrid.dat` (`ni nj`, then x y zb of every node, i fastest),
sets `G 50 2` in ctrl.txt and makes DIVEMesh's grid the logical box of the
curvilinear one (B 10's x and y and B 1: ni x nj cells; its heights kept), one undo
step. Then *Save* and *Run DIVEMesh*. The sides keep their numbers: 1 is the
upstream end (i = 0), 4 the downstream end, 3 and 2 the banks. With `G 50 2`, the
set-up draws the domain, its sides and the grid (*Curvilinear grid*, on the bed)
where the nodes are, not DIVEMesh's logical box.

The corridor is an item of the scene, **River corridor** (*Add → River corridor*
lays one out at once: along the thalweg with geo.dat, else along the domain). It
draws the banks and their points in yellow and the grid it makes; *Points* and
*Grid* in its properties switch them off. Selecting it in the set-up brings the
River tab forward. **Remove** (in the scene, or in the River tab) takes the
corridor away with its `corridor.json`; **Reset** (in its properties, or in the
River tab) lays it out again the way it was made - along the domain, over the area
drawn, along the river drawn on the map, along the thalweg with its margin, or
fitted to the bed from any of these - dropping the dragged points and keeping the
grid's settings. Each is one undo step.

The corridor is kept in `corridor.json` in the case folder. In a script:

```python
session.start_corridor([0, 200, 0, 20], points=12)   # or along the thalweg:
session.auto_corridor(margin=5.0, points=12)
# or the river drawn on the map first, the domain and the bed made for it:
session.draw_river([(0, 92), (125, 106), (250, 96), (400, 90)])
session.corridor_domain(width=60.0)   # B 10 around it; then make_geo_dat("best")
session.create_river(60.0, points=12, margin=2.0)   # fitted to the bed
session.move_corridor_point("left", 5, 90.0, 28.0)
session.set_corridor_options(points=16, curve="bspline", cells_along=100,
                             cells_across=10, smoothing=100, slope=0.001)
session.reset_corridor()     # as it was made, the dragged points dropped
session.make_corridor_grid()
```

## A multi-block grid

The *Blocks* tool (Guided tab, *Domain and grid › Multi-block and curvilinear
grids*) lays a multi-block grid: blocks of curvilinear cells that
meet along their faces, node on node, for REEF3D's SFLOW and NHFLOW (`G 50 1`,
DIVEMesh `R 20 1`, `blocks.dat`). Block 0 is the grid of the run (DIVEMesh's
logical box); the blocks 1.. lie beside it, a river reach and the harbour it runs
into, say.

The topology is kept in `blocks.json` in the case folder: the *corners*, the
*edges* between two corners (cells, a grading ratio, straight or curved through
their points) and the *blocks*, each with its four faces `i0`, `i1`, `j0`, `j1`
(-i, +i, -j, +j) as chains of edges (`"-e"` runs edge `e` backwards). Blocks that
share an edge share its nodes: that is the interface. Each block is meshed by
transfinite interpolation from its faces, then smoothed by Winslow's equations: on
grids half as fine first, then until no node moves more than a ten-thousandth of a
cell (*Smoothing*: the most sweeps on each grid). The nodes of a wall slide along it
for the first 200 sweeps, so cells stay square at the banks (not on a face that is
partly an interface, a river joining it: there they stay even). A change to one
block makes only that block again.

- **Start** lays one block over the domain, **Draw** one over an area you drag in
  the 2D top view (a further one when there are blocks), **From corridor** makes
  the River tab's corridor block 0. **Remove** takes the blocks away with
  `blocks.json`.
- In the 2D top view: **Drag points** moves corners (the points of their edges
  go along, the more the nearer they are) and the points of curved edges;
  **Cut edge** cuts the edge clicked in two at that point (a new corner);
  **Add block** puts a block outside the edge clicked, *Depth* deep with *Cells*
  across, sharing that edge. Esc stops. Each change is an undo step.
- **Block**: its name, smoothing and four faces. A face shows its edges, cells and
  interfaces; a face without an interface is a wall, or open: *Inflow* (a
  discharge, m3/s) on the -i face, *Outflow* (a water level, m) on the +i face.
  **Block 0** makes the block chosen the grid of the run; **Remove block**.
- **Edge**: cells (they go on to the opposite face and through the blocks beyond,
  so the counts always match), curve and grading. **Finer** and **Coarser** double
  or halve every edge. **Pick edge** (in the 2D view) chooses the edge clicked.
- **Import blocks.dat**: a grid made elsewhere (a script, another program) as the
  case's blocks, to go on with here. Each face is cut where another block's face
  starts or ends on it; the pieces are edges *through their nodes* (the nodes kept
  exactly; more or fewer cells keep their grading), shared where two faces have the
  same nodes: the interfaces. The boundaries come from control.txt (C 11 – C 14 of
  block 0: an inflow with W 10, an outflow with F 62, other codes *open*) and the G 54
  lines of ctrl.txt. The inside of each block is made again (2000 sweeps of
  smoothing). Without geo.dat the nodes' bed is written as geo.dat, so *Make grid*
  gives it back.

### Coasts and estuaries

The faces of the blocks of a coast or an estuary lie on land a little beyond the
water, smooth, and the shore inside them is wetted and dried. Three tools lay them:

- **Circular arc** (an edge's *Curve*): through the edge's corners and one point,
  the open sea's side of a block round a mouth. Made an arc, a straight edge bulges
  out of its block by a quarter of its length; drag the point.
- **Spacing**: *By the cells at its ends* spaces an edge's nodes by the length of
  its first and last cell (*At the start*, *At the end*), growing evenly from one to
  the other (60 m at a mouth to 1.5 km offshore, say), or, with a *Largest* cell, by
  *Growth* from each end up to it (fine at both ends of a bay). The cells follow from
  the edge's length; *And the edges across the blocks* gives the edges whose cells
  go with it the same spacing, turned their way, and they all take the most cells
  any of their spacings asks for. After corners were moved, **Cells from spacing**
  sets the counts again. The tab says how long the end cells are now.
- **Along the water** (with geo.dat): **Follow the water** lays the edge on land,
  *Margin* m from the water below *Water below* (F 60), bending no tighter than
  *Bend radius* (land spits and inlets narrower than twice it are passed over, never
  nearer the water than the margin, to about a third of the smaller of margin and
  radius). It runs along the shore between the points nearest its corners, the way
  round nearer to where the edge is now; *Its corners onto the shore* moves them
  there (off: they stay, the edge joining the shore from them). Dragging one of its
  corners lays it again, so a corner slides along the coast; dragging a point of it
  shapes it by hand from then on (*Stop following* too).

A face of block 0 can be **open**: its condition is set in ctrl.txt by hand:
DIVEMesh's side keeps its code (C 11 2), no W 10 or F 62. The other blocks' open
faces are an inflow or an outflow (G 54).

### The tide at the open sea

A face of block 0 can take the **tide**: REEF3D drives it as an open edge (B 520
method 3, a Riemann edge) with background 1, the water level the *Tide* box writes:

- **From** *Tidal constituents* (a line each: name, amplitude in m and Greenwich
  phase in degrees, as tide tables, FES2014 or TPXO give them: M2, S2, N2, K2, K1,
  O1, P1, Q1, M4, MS4), with the nodal corrections and astronomical arguments of
  *Start*; *A tide gauge, observed* or *predicted* (*Find* lists the gauges nearest
  to the case, as the Sea tab; its mean over the run taken away: gauges have
  datums of their own); or *A file of levels* (time and level a line: seconds from
  the start, or dates and times in UTC).
- *Start* (UTC, t = 0 of the run), *Length* and *Every* make the series
  `background-1.dat` ("t eta 0 0": no background current, as for a standing tide at
  a coast; *With the long-wave current*: "t eta", REEF3D adds eta sqrt(g/h) along
  the direction). *Ramp*: the tide rises from nothing over that time (B 510).
- *As constituents in REEF3D* writes the constituents as B 511 instead (REEF3D sums
  them; the nodal corrections of the start held over the run).
- *Travels along the coast* (B 515): the tide holds at a point (*Holds at x*, *y*)
  and travels along *Direction* at the long-wave speed of *At the speed of* metres
  of water: a tide running along a coast past the open side.

**Write the tide** writes `background-1.dat` and B 510 (B 511, B 515) in ctrl.txt,
one undo step. Then the face's boundary *Tide*; *Make grid* writes DIVEMesh's side
(C 1x 2) and an open edge for each tide face: B 520 (method 3), B 521 (the face's
edge of block 0: -i x-, +i x+, -j y-, +j y+), B 523 (background 1); zones of
other kinds are kept, B 90 1 (and B 92 0 without waves) set. REEF3D takes tide
edges on block 0 only.

**Attach river** (the *River* box) puts a river block on a part of the chosen
edge (one on the outline): along the river drawn in the River tab (*Draw the
river*; else the corridor's line), from upstream to where it meets the edge. The
edge is cut there, *Cells across* of its cells wide (or as many as make *Width*),
and the river block runs upstream from the cut, its banks parallel to the river
and bending onto the cut's ends, cells *Cell length* long (twice those across when
not given). Its i runs downstream: the *Discharge* comes in at its -i face (G 54).
Its banks are edges to drag, space or lay along the water like any other.

### A river over time

A block 1.. takes its discharge (or its water level) **over time** in the *Over
time* box, for the block chosen in the *Block* box:

- **Face**: the discharge in at its -i face (`discharge-<b>.dat`, REEF3D's
  `G 54 b 3 b`) or the water level at its +i face (`waterlevel-<b>.dat`,
  `G 54 b 4 b`); b is the block's number in the Blocks tab.
- **From** *GloFAS*: the river's daily discharge (Copernicus, 5 km, from 1984, via
  Open-Meteo) at the middle of the face, hourly between the days, from *Start* over
  *Length* (needs the case's georeference). Or *A file*: "time value" a line, the
  time in seconds from the start of the run or a date and time (UTC, taken from
  *Start*); a header and `#` comments are skipped. A gauge record from SNIRH, the
  USGS or NVE as exported does.
- **Length**: the series cut to the run (its values at 0 and at the end
  interpolated); *the file's* keeps the file's times. **Times** scales the values
  (a tributary's share, a gauge upstream of the face).

*Write the series* writes the file (`#` lines saying where it came from) and makes
the face's boundary the series; with the grid made (G 50 1 in ctrl.txt) the G 54
lines follow at once, else at *Make grid*. The face's row then shows the file; a
value typed there makes it constant again. REEF3D interpolates linearly in time and
holds the end values. The level at an outflow still rises from F 60 over F 64's
steps. Block 0 has no G 54 face: its river is the Sea tab's *River*
(`hydrograph.dat`, B 60 2).

`G 54 b 3 n` and `b 4 n` need a REEF3D with the multi-block G 54 time series
(types 3 and 4). In a script:

```python
session.write_block_series(5, "2026-01-19T00:00", days=30, glofas=True)
session.write_block_series(5, file="almourol.csv", start="2026-01-19T00:00", scale=1.05)
session.write_block_series(2, file="levels.txt", outflow=True)
```

### Pieces for the processes

REEF3D runs each block 1.. on one process, and shares block 0 out over all of them
(DIVEMesh). A large block beside a small block 0 then keeps one process busy while
the others wait. *Pieces* writes a block as that many blocks in blocks.dat, cut in
equal parts along i or j; the pieces meet node for node, the G 54 lines name the
pieces at the faces (an inflow on the first piece, an outflow on the last). The
blocks stay one block here, to edit. A block with an inflow or outflow is cut along
i; pieces need 5 cells at least along the cut.

**Balance** cuts the blocks 1.. for the processes of M 10. Each block gets about
as many pieces as fit a process beside its share of block 0, then one more cut at
a time where it helps most, until the busiest process has at most 5 % more cells
than the mean (each piece also costs some exchange). Under *Rules* the tab says
how the processes share the cells, as REEF3D does it: block 0 with its ring evenly
over all, then the pieces, the largest first, each onto the process with the
fewest cells. The set-up draws the cuts as lines and names a block's pieces.

So a coast with an estuary is laid out in a few steps: one block over the sea, its
corners where the coast meets the open sea and on the banks of the mouth, its open
side an arc, its two sides along the water, spaced from fine at the mouth to coarse
offshore; then *Add block* at the mouth for the narrows and again for the bay, its
far corners on the river, its sides along the water; *Attach river* on the bay's
far side; *Balance* for the processes.

The tab lists the **rules** the grid breaks, and the set-up marks them where they
are (red: errors, Make grid waits; orange: warnings):

- the edges of a face must join up, corner to corner, and opposite faces have the
  same number of cells; no folded or left-handed cells;
- block 0's interfaces cover whole faces (blocks 1.. may meet several blocks on a
  face), and the block behind an interface is at least 5 cells deep (8 next to
  block 0: DIVEMesh `R 21`, a warning below that);
- inflow only on a -i face, outflow only on a +i face, never on an interface, and
  with a value; block 0 has at most one of each;
- warnings: corners with 3 or 5 blocks around them, poor cells.

The set-up draws the blocks in yellow with their corners and names, the grid of
each and the quality of its cells (*good*: angles of 45° or more and a size jump
of at most 1.3 to the neighbour; *fair*: 30°, 2; *poor*; *folded*).

**Make grid** writes `blocks.dat` (the number of blocks, then per block `ni nj`
and x y zb of every node, i fastest; the bed from geo.dat or flat), `R 20 1` and
block 0's box and sides (B 10's x and y, C 11 – C 14) in control.txt, and in
ctrl.txt `G 50 1`, one `G 54 b t v` per open face of the blocks 1.. and, for an
open face of block 0, `B 60 1` with `W 10` or `F 62`: one undo step. Then *Save*
and *Run DIVEMesh*.

The blocks are an item of the scene, **Multi-block grid** (*Add → Multi-block
grid*); *Points*, *Grid*, *Quality* and *Rules* in its properties switch the marks
off. In a script:

```python
session.start_multiblock([0, 100, 0, 50], cells=(20, 10))   # or:
session.multiblock_from_corridor()
session.extrude_block("b0_e", 60.0, cells=12)     # a block outside edge b0_e
session.split_block_edge("b0_n", 50.0, 50.0)
session.move_block_vertex("b0_ne", 102.0, 55.0)
session.set_block_edge("b0_e", cells=16, curve="through", ratio=1.0)
session.set_block_face(0, "i0", "inflow", 50.0)
session.set_block_face(1, "i1", "outflow", 2.5)
session.set_block_face(0, "i0", "open", 2)        # C 11 2, its condition by hand
session.write_tide("2026-01-19T00:00", days=30,
                   constants="M2 1.00 61\nS2 0.35 89\nN2 0.21 44\nK1 0.07 52",
                   direction=90.0, reference=(43761.1, 42647.5), depth=5800.0)
session.write_tide("2026-01-19T00:00", days=3, gauge=session.find_gauges()[0])
session.set_block_face(0, "i0", "tide")           # B 520 3 / B 521 / B 523 at Make grid
session.set_block_edge("b0_w", curve="arc")
session.set_block_spacing("b0_s", 1500.0, 60.0)   # first and last cell (m), across
session.set_block_spacing("b1_n", 150.0, 150.0, largest=300.0, growth=1.05)
session.follow_water("b0_n", margin=800.0, radius=3000.0)   # with geo.dat
session.fit_block_cells()
session.import_blocks(smoothing=2000)              # the case's blocks.dat
session.attach_river("b2_n", cells=16, step=100.0, discharge=336.0)
session.set_block_options(2, pieces=3, split="i")  # written as 3 blocks
session.balance_blocks()                           # for M 10's processes
print(session.multiblock_balance().text())
issues, quality = session.multiblock_check()
session.make_multiblock_grid()
```

## On the map

The *Map* tool (Guided tab, *Bed and terrain › Map and bathymetry*, or the *Map* button in the Set-up panel) places the
case on the Earth: its georeference
(`georef.json`), the domain drawn on a background map, and `geo.dat` made from a
bathymetry survey ([Maps and the place of a case](maps.md)).

## The sea at the case

The *Sea* tool (Guided tab, *Waves › Sea from hindcasts*) reads the sea at a
georeferenced case, for its waves and its
boundaries, and the water measured nearby, to compare a run with. *Source* chooses
where the sea comes from (*Automatic*: MET Norway in its waters, Open-Meteo
elsewhere):

- **MET Norway** (thredds.met.no; Norwegian waters): **NORA3** (waves and wind, 3 km,
  hourly, from 1959, a month or two behind, with 2D spectra) and **NorKyst** (water
  level and current, 800 m, hourly, from 2017-02-20: v2 to 2023, v3 from 2024).
- **Open-Meteo** (open-meteo.com; anywhere): **ERA5** waves and wind (ECMWF's
  reanalysis, 0.5°, hourly, from 1940, a few days behind; no 2D spectra) and
  **Météo-France's** sea level with the tide and the surge and its surface currents
  (SMOC, 8 km, hourly, from 2022). Free for non-commercial use; for commercial use
  give the key of an Open-Meteo plan in *API key* (kept in LAGOON's settings).
- **Open-Meteo, CERRA wind**: as Open-Meteo, the wind from **CERRA** (the Copernicus
  European Regional Reanalysis, 5.5 km, hourly, Europe, 1985 to mid 2021 on
  Open-Meteo) instead of ERA5's 0.5°: closer to the coast and in fjords and
  estuaries. CERRA has no waves (they stay ERA5's); where or when it has no wind
  (outside Europe, after mid 2021) ERA5's stands in, and the table says for how
  many hours.

It reads at the middle of the wave generation side (C 1x = 6), else at the domain's
centre; the tab says where and from which source.

- *Find storms*: the largest wave events at the case in the years chosen (Hs, at
  least three days apart), with Tp, where they come from and the wind. Choosing one
  sets the time window (a day before its peak to 12 hours after) and the hour of the
  spectrum (its peak). Reading a year takes some seconds.
- *Show the conditions*: Hs, Tp, direction and wind and the water level and current
  over the window, as time series items (*NORA3 waves …*, *NorKyst sea …*, or *ERA5
  waves …*, *Open-Meteo sea …*). They are tables in the case's `LAGOON_Sea` folder,
  time 0 at the window's start (UTC, written in the header); `beta` is where the
  waves go in the model (from its x-axis, as B 105), `u`, `v` the current in the
  model's frame, `level` the still water level (F 60) plus zeta. NorKyst's current
  is depth-averaged, Open-Meteo's at the surface.
- *Write spectrum-file-2d.dat* (MET Norway): NORA3's 2D wave spectrum (30
  frequencies, 24 directions) at the hour chosen as REEF3D's `spectrum-file-2d.dat`
  in the case folder: the directions within ±90° of the mean, turned into the
  model's frame (its rotation and the grid's north), the energy per rad/s and rad.
  With *Set ctrl.txt to them*, the wave generation follows it: B 85 11, B 92 31, B
  93 Hs Tp, B 105 the mean direction (its origin kept), B 130 1.
- *Set the waves (JONSWAP)* (Open-Meteo): ERA5's Hs, Tp and mean direction at the
  hour; with *Set ctrl.txt to them* a JONSWAP spectrum: B 85 2, B 92 31, B 93 Hs Tp,
  B 105 the direction (B 88, the peak enhancement, and the spreading B 130 stay as
  they are). Where Open-Meteo serves no peak period, ERA5's mean period stands for
  Tp (the table says so).
- *Write boundary hydrographs*: the water level and discharge along the sides of
  the domain over the window: per side `hydrograph_FSF_<n>.dat` (time, water level)
  and `hydrograph_Q_<n>.dat` (time, discharge into the domain), n = 1 x min, 2 y
  max, 3 y min, 4 x max; the sides more than half in the water, or those chosen. The
  discharge is the current across the side times the water depth, the level the
  still water level plus the mean zeta along it. NorKyst gives its own depth;
  with Open-Meteo the depth comes from the case's bed (geo.dat, else the bottom of
  the domain, B 10), and its sea level and current, asked about every 4 km along
  the sides (its resolution), are interpolated between. A *Boundaries* time series
  shows them all. With *Set ctrl.txt to them*: B 440 n n (the side as a patch), B
  421 n 1, B 422 n 1. The User Guide gives patchBC for SFLOW and CFD.

### A river

*River (GloFAS)*: the daily discharge of the river at the case from **GloFAS** (the
Copernicus flood service, 5 km, from 1984; through Open-Meteo, anywhere), hourly
between the days over the window, time 0 at its start. It is read at the upstream
end of the case's river corridor (the end nearer an inflow side), else at the middle
of the inflow side (C 1x = 1), else at the domain's centre; the tab says where, and
the message which GloFAS cell answered and how far it is. As `hydrograph.dat` for
ioFlow (B 60 2), or as `hydrograph_Q_<n>.dat` for a side as a patch (B 440, B 421).
A *GloFAS river* time series shows it. GloFAS is a model on a 5 km river network:
small rivers may not be in it, and a point near a confluence may take the
neighbour.

### Tide gauges

*Find gauges* lists the tide gauges nearest to the case (300 km at most) of
**Kartverket** (Norway: observations and the tide predicted, relative to mean sea
level, every 10 minutes), **NOAA CO-OPS** (USA: observations every 6 minutes and
predictions, relative to MSL) and the **IOC** Sea Level Station Monitoring Facility
(the world: raw observations of many agencies, without a datum: given about their
mean over the window, not quality-controlled). *Show the measured water level*: the
observed, the predicted and the surge (observed minus predicted) over the window,
and `level` the still water level plus the observed, as a time series (*NOAA gauge
8518750 …*) to compare the run's gauges with. *Use it as the water level at the
sides*: the observed level (gaps filled linearly) as `hydrograph_FSF_<n>.dat` at the
sides chosen above (B 440, B 422).

ctrl.txt changes are one undo step each and are saved with the input files; the
script repeats them as `set_input_text`. In a script: `session.find_storms(2015,
2024, source="Open-Meteo")`, `session.sea_conditions("2020-01-05T00:00Z",
"2020-01-06T00:00Z")`, `session.write_spectrum("2020-01-05T04:00Z")`,
`session.write_waves("2023-03-10T06:00Z")`, `session.write_boundaries(start, end,
sides=[1, 4])`, `session.river_discharge(start, end, target="B 60")`,
`session.find_gauges()`, `session.gauge_levels("NOAA:8518750", start, end)`,
`session.gauge_boundaries("Kartverket:TRD", start, end, [4])`.

Name the data when you publish results made with them: MET Norway (NORA3,
NorKyst; NLOD 2.0 / CC BY 4.0); Open-Meteo.com (CC BY 4.0) with Copernicus/ECMWF
(ERA5, GloFAS) and Météo-France / Copernicus Marine (sea level, currents);
Kartverket (NLOD 2.0), NOAA CO-OPS, the IOC Sea Level Station Monitoring Facility.

## Checking the input

*Check* (in the Set-up panel) looks at the input before a run, as it is saved:

- each file's commands, as for the editor (unknown commands, missing values, a
  command with no effect in the solver);
- the number of processes (M 10) in both files, and DIVEMesh's grid file for each
  (`DIVEMesh_Grid/grid-000001.dat` ...): a grid made for fewer processes, none at
  all, or a `control.txt`, `geo.dat` or `solid.stl` changed after DIVEMesh made it;
- hydraulic structures, vegetation, water quality and the subgrid: their files, what is
  missing in them, and what they do not work with;
- the STL surfaces the run reads: open edges, parts that overlap (water in the run), walls
  thinner than two cells ([Solids from parts](#build-a-solid) joins them);
- floating bodies from STL (X 180 1): a hull that is missing (REEF3D then hangs at its
  start) or binary;
- REEF3D::CORAL (Z 40 1): `coral.txt` itself, as CORAL reads it when the program is there
  (`bin/CORAL`), else as the parts editor checks it, with the files it names; and how it
  fits the case: which floating bodies `fluid_body` takes (in FNPF all or none, not with
  A 310 5), a body that does not start in its hull, X 11 without a joint that holds the
  body, X 310 and X 500 that CORAL replaces, the still water level, density and gravity on
  both sides, lines and members that would not see REEF3D's waves, a structure outside of
  the domain, what `fluid_sheet` does not go together with;
- no output (neither P 20 nor P 30, nor the free surface of FNPF and NHFLOW, P 180 1 with
  P 181 or P 182), no end (neither N 41 nor N 45);
- what the run will cost: the cells, per process (a note for very few or very many),
  and, when the last run in the folder had the same grid, the time per iteration and
  for N 41.

Errors (REEF3D or DIVEMesh would stop) come first, then warnings and notes. A
finding in a line of `ctrl.txt` or `control.txt` is a link: it opens the file's
tab with that line selected; one in `coral.txt` opens its part in the CORAL page. `session.check_input()` gives the same in a script.

## Running DIVEMesh

*Run DIVEMesh* (in the Set-up panel, the toolbar in the set-up, *File → Run
DIVEMesh*) saves `control.txt` and runs DIVEMesh in the case folder; its output
shows in the panel's *DIVEMesh* tab and is kept in
`DIVEMesh_Log/DIVEMesh-run.log`. While it runs the button is *Stop DIVEMesh*.
When it has finished, the set-up shows what it made: its grid, the solids
(`REEF3D_Solid.vtp`) and the bed (`REEF3D_Topo.vtp`, as a *Bed* item of the
set-up).

LAGOON looks for the program as `LAGOON_DIVEMESH`, `DiveMESH` on the PATH, then
in a source build (`~/Codelite/DIVEMesh/bin/DiveMESH` from make,
`~/Codelite/DIVEMesh/src/Release/DIVEMesh` from CodeLite); if none is there, it
asks for it once and remembers it.

## DIVEMesh's grid

The *DIVEMesh grid* item draws the grid lines on the faces of the domain: by
default the bottom and the two faces at the back of the usual view (*Faces*:
bottom and back, bottom, back, outside). A fine grid is drawn with every n-th
line, so a face has a few hundred lines at most (*Every n-th line*: 0 for that,
1 for every line); the planes between the MPI ranks of DIVEMesh's partition
(M 10) are drawn in orange. Before DIVEMesh has run, the item shows the uniform
grid `control.txt` sets up (B 10 with B 1 or B 2); a stretched grid (B 101 –
B 103) shows once DIVEMesh has made it. The item's properties give the number of
cells and the smallest and largest cell sizes along x, y and z.

FNPF and NHFLOW scale DIVEMesh's heights to σ (0 – 1) and stretch them from the bed
to the water. Their grid, and the domain, are drawn from the bed's lowest point
(geo.dat, else B 10's bottom) to the still water level (F 60), with the levels
spaced as DIVEMesh spaced them: as ParaView shows the results at the start, whatever
heights B 10 gives (0 – 1 m, or a box higher than the water).

## The set-up sketch

*File → Export figure → Case set-up* draws the set-up as a paper figure:

- the **plan view**: the bed in colour (geo.dat, or the bed of the results) with
  its scale and the coastline at the still water level; the sides (inflow with its
  discharge W 10, outflow written beside them), relaxation zones hatched, gauges
  and probes numbered, DIVEMesh's solids filled; for a refined grid (G 1) the
  refined tiles of each level, the boxes given (dashed) and faint lines of the level-0
  grid;
- the **side view**: a section through the middle of the domain, the bed filled
  with sand and the water above it, the zones it crosses hatched; a long, flat
  domain gets a vertical scale, given in the title (only the side view for a 2D
  case); the refined levels in it too, in CFD with their heights;
- a **table of the main facts**: module, domain, cells, still water, waves,
  generation and absorption, inflow, simulated time, output interval, refinement,
  processes;
- for a refined grid, **the levels**: their cell size and how many columns (cells in
  CFD) each has, against a uniform grid as fine as the finest level; cells the run
  flags by itself (G 12, G 20 – G 27) come on top;
- the legend.

For FNPF, NHFLOW and SFLOW, whose σ-grids reach from the bed to the free surface,
the heights come from the bed (geo.dat) and the still water level, whatever
heights B 10 gives. The same from the command line:

```bash
lagoon-setup ~/runs/flume                  # flume-setup.pdf beside the case
lagoon-setup ~/runs/flume sketch.png --width 190
lagoon-setup ~/runs/flume --describe       # the main facts as text
```

`--describe` lists the files found, the module (A 10), the domain and grid, the
kinds of the sides, the still water level and waves, how many gauges, probes and
other signs there are, and what does not fit together (M 10 differs between
`control.txt` and `ctrl.txt`: REEF3D would stop).

In a script, `lagoonviz.core.data.setup.read_setup` gives the set-up of a folder
and `lagoonviz.render.setup_sketch.setup_figure` its sketch:

```python
from lagoonviz.core.data.setup import read_setup
from lagoonviz.render.figure import FigureSpec, save_figure
from lagoonviz.render.setup_sketch import setup_figure

setup = read_setup("~/runs/flume")
print(setup.describe())
save_figure(setup_figure(setup, FigureSpec(width_mm=140)), "flume-setup.pdf")
```

A session edits the input files and runs DIVEMesh the same way the panel does:

```python
from lagoonviz.core import Session

session = Session()
session.open_case("~/runs/flume")                    # not run yet: the set-up
session.set_input("control.txt", "B 1", [0.025])      # finer cells
session.add_input("ctrl.txt", "P 51", [12.0, 0.5])    # one more wave gauge
session.save_inputs()
session.run_divemesh(on_line=print)                   # its grid, solids and bed
```
