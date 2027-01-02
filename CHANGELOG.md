# Changelog

## Unreleased

- Fixed: the refinement lines of an AMR surface were not complete (Alexander, SFLOW's Thacker bowl):
  a patch's outline broke off wherever a finer patch touched its border. Outlines and grid lines now
  go wherever any grid shows the water at their place; over dry land they are still left out.
- **Slices along a line and at an angle** (*Add → Slice along a line…*, *Slice at an angle*, or a
  slice's *Normal*): an upright cut along a line drawn on the result (a river's cross-section, the
  way through a scour hole), or a plane in any direction, turned and leaning. Coloured by the
  *velocity along* the cut or *velocity across* it, with grid lines, arrows, contour lines and flow
  textures as any slice. An upright one reads only the columns beside it from a LAGOON store (0.1 s
  for 12 million points). Scripts: `session.add_slice_along`, `add_slice_at_an_angle`.
- **Vertical profiles after the run** (*Profiles* in the view's bar, *Add → Vertical profiles after
  the run…*): the velocity, pressure, turbulence from the bed to the surface at places clicked, read
  from the 3D outputs of CFD, NHFLOW and FNPF. At the time shown or as a mean over time, over z, the
  height above the bed or the share of the depth, with the lowest and highest values, the
  logarithmic law (shear velocity and roughness height), measured profiles and the same places in
  another run. In a panel of their own, at their places in the 3D view, as a CSV table and as a
  figure. Scripts: `session.add_vertical_profiles`.
- **Same view for another run** (*View → Same view for another run…*, Ctrl/Cmd+Shift+V): another run
  with the items, colours, cuts, camera and light of the one shown, in its place or beside it, as
  one undo step. The runs in the same folder are in a list. Colour ranges are the same in both
  unless switched off. Gauges, sections, discharge lines and statistics placed in LAGOON are read
  from the other run; what does not fit is said. Works between solvers and for coupled runs.
  *Save this view…* and *Use a saved view…* keep a view as a file (`.lagoonview`), `lagoon-render
  --like` draws any run so. Scripts: `session.show_run`, `same_view`, `save_view`, `use_view`.
- Fixed: an item moved to an output without its variable kept the flow texture and the iso-line of
  that variable, and was not drawn.
- Fixed: axis labels at steps of 0.25 and 2.5 were rounded (0.2, 0.5, 0.8).
- Fixed: *Compare side by side*: an item whose data was still being read when a view was given to the
  other case was drawn in both views.
- Campaigns that look for a goal, and the numbers a goal offers: the **transmission counts over the wave
  that arrives**, separated from what the structure sends back by three gauges or more in front of it,
  no longer over the wave height of the input. Where much is reflected less arrives than the input
  says, and the structure looked better than it is. Cases without a scenario have it too when they have
  three gauges in front of a body or a solid box. Searches made before keep their formula: make them
  again.
- A wave height that varies in a campaign without a scenario is that of each run in the formulas of a
  goal; it was that of the first case.
- A campaign can be held by another program that works with the same queue (`hold_campaign(..., by=)`):
  *Go on* is then left to that program, also when the campaign is taken out of the queue and opened again.
- Run mode: *Campaigns* is only there when there is one; *Open a campaign…* is beside the other buttons
  that add runs. A script or another program can make a campaign's folder too.
- Fixed: a damaged `goal.json` of a campaign stopped what is shown of it.
- Grid studies of a 2D case with a `coral.txt` say that its masses and springs do not follow the cells.
- For scripts: what the numbers of one run need is in `lagoonviz.core.run_numbers`, what reads the folder
  of a campaign in `lagoonviz.core.run_sets`.
- **Wave basin**, a third look with natural water beside *Sea* and *Harbour* (*View → Viewport
  look*): the run as a model in a hydraulics laboratory. Clear turquoise water over a painted
  floor, seen as the waves bend it, with their net of light; a hall whose windows and lamps are
  mirrored by the computed waves; a wave maker, the run's gauges on stands, bodies painted yellow.
  As large as the domain asks for. The hall is drawn, not computed, and can be switched off.
  *Soft light* spreads the light of its lamps and windows, so that their shapes are not mirrored.
- The Sea, Harbour and Wave basin looks are quicker: the water is drawn with no more triangles than
  can be seen from where one looks. In Wave basin it also looks for what it mirrors and what lies
  under it only where there is something; and in the 3D view, where the graphics card cannot keep
  up, that look is drawn with fewer pixels while the view is turned or the run plays, and in full
  once it stands still. Pictures and films are always in full.
- A password asked for when a case on another computer is opened can be typed: "Connecting…"
  came over the question and blocked it. A wrong one is said to be wrong when ssh asks again.
- A case on another computer: the status bar says when the connection is lost, not only when
  it is there again; and the reason noted is no longer a warning of Python's that has
  nothing to do with it (macOS).

## 1.0.0rc5 (fifth release candidate)

The first release on PyPI. Its main points on a page: `docs/whats-new.md`.

### Runs that went on from a checkpoint are one run

- After *Go on…* (or `I 45` in ctrl.txt) every item shows the run from its start: free surface, volume,
  bodies, mooring lines, particles and refined blocks. The view had only the part since then, as REEF3D
  begins a new LAGOON store and keeps the one before as `*.lagoon-earlier`. It works for VTU and VTP
  files too, on another number of processes, and from a checkpoint before the last output.
- *Clean up case folder* no longer offers the stores the run shown needs.
- The Run mode gives REEF3D's own message when it stops with one ("X 180 1 reads the hull from
  floating.stl, ..."), not only the exit code.

### Solids from parts

- *Structures › Build a solid*: a solid put together from boxes, cylinders, cones, pipes, spheres,
  wedges, outlines pulled up, profiles along a line and STL files, each added, subtracted or
  intersected, turned, moved, copied in a row. The result is one closed surface, written as
  `solid.stl` or the hull of a floating body with the command that reads it; the parts stay in
  `solids.json`. In a script: `session.add_solid_part`, `change_solid_part`, `import_solid_part`, ...
  New dependency: manifold3d.
- *Check* and *Ready to run?* look at every STL a run reads: open edges, parts that overlap (DIVEMesh
  and REEF3D make water of the overlap), walls thinner than two cells; and a `solid.stl` that S 1 1
  reads but is not there.
- Fixed: after `solid.stl` was changed, DIVEMesh's solids were drawn as they were in its last run.
- Fixed: undoing the writing of a case file failed when the file before was not text.

### Build a solid: a page one can follow

- The page goes from top to bottom: what is built, *Add a part…*, the parts, the numbers of the one
  selected, and what is left to do (*Put it in the grid*, *Let it float…*). Before, the numbers were
  below the edge of the window, and so was what went wrong.
- *Add a part…* shows the shapes and the whole structures as pictures, in groups, and asks whether the
  part is added or cut out.
- A new part stands beside those that are there; it was put into the middle of them, where it could
  not be seen. A part that is cut out goes through the one selected.
- An installation without the package `manifold3d` says so on the page and installs it when asked;
  every *Add* failed there. Numbers may have a comma (0,5).
- Every tool of the *Guided* tab gets the size it needs. All of them were as wide as the widest, CORAL,
  and as high as the highest, *River*, and were cut off at the window's edge.

### Whole structures in the solid builder

- An ogee weir with piers, a lock chamber, an embankment with culverts, a caisson, a monopile with
  scour protection and a simple ship's hull, each one part with the numbers an engineer has for it
  (crest level and design head, sills, inverts, CB). They begin with sizes that go with the case;
  *Take apart* makes ordinary parts of them (`session.take_solid_part_apart`).
- Nine more: bridge piers with their deck, a stepped spillway, a piano key weir, a vertical slot fish
  pass, a broad-crested weir, a rubble mound breakwater, a semi-submersible, a jacket, tetrapods.
- *Check* no longer warns of `A 593` with `A 590` and `B 230` together: REEF3D turns both rightly now.
- *Check* no longer takes a surface that runs out flat, as a weir's toe, for a thin wall.

### Ready for the first release

- The notes of a release are a page, `docs/whats-new.md`; the changelog's section is longer than
  GitHub takes for one.
- Python 3.14 is tested, too: uv takes the newest Python by itself.

### Start a case in the set-up

- With no case open the *Set-up* shows how to start one: an empty case, from a scenario, on the map, a
  CFD box in the waves of FNPF, or the guided first run. Before, it only asked for a case folder, and
  showed settings that belonged to none. *New* beside the case's name has the same.
- **Empty case** is new: the solver, the domain, the water depth and the cells give a tank of still
  water that runs as it is with SFLOW, FNPF, NHFLOW or CFD, to add waves, a flow, structures or bodies
  to. *File → New case…* does this now instead of making two blank files.

### The set-up on REEF3D's hans_dev of 30 December 2026

- New commands: A 418 (the shore reflects by its slope, linear FNPF), Q 94 and Q 95 (CPM), R 130
  (groundwater) and S 226 (soil). G 8, G 9, G 17, G 28 and G 29 are gone, as in REEF3D.
- *Check* knows REEF3D's old commands: the 78 it leaves out, and those it stops at, with what to take
  instead: N 60 for A 270, A 300, A 500, A 759 and N 68, A 510 11 for A 534 1. They are not offered
  any more.
- Defaults are the program's own. Eleven were out of date, among them A 518 (1, wall function),
  A 531 (10), Q 59 (8.3), C 15 (5) and P 18: REEF3D writes the LAGOON store without being asked, and
  *Check* no longer says it is off. Where REEF3D chooses by the case (N 40, N 47, T 41, ...), it says so.
- The third fluid of CFD (F 300 to F 399, W 6, W 7, P 351, P 352) is no longer offered: retired in
  REEF3D.

### Coupled runs with REEF3D::CORAL: checked before they start

- *Check* and *Ready to run?* now read `coral.txt` too (Z 40 1): what CORAL would stop at, files that
  are missing, and how the model fits `ctrl.txt` and the hulls: bodies CORAL does not take, a body that
  starts beside its hull, X 11, X 310 and X 500 beside CORAL, water level, density and gravity that
  differ, a structure outside of the domain. A finding leads to its part in the CORAL page.
- The hulls of the floating bodies (X 180 1) are drawn in the set-up. *Check* names a `floating.stl`
  that is missing or binary; REEF3D hangs without it.
- Fixed: a `coral.txt` without `fluid_coupling` was drawn too high, by the still water level. Bodies
  with an `offset` (decay tests) are drawn where they start; crosses fit small flumes.
- The parts editor knows 13 more keywords: `shell`, `fluid_sheet`, `hawser`, `fender`, `contact`,
  `winch`, `lifted`, `transfer`, `skirt_loss`, `line_contact`, `modal_damping`, `cable_fatigue` and its
  output. It names words that are most likely typos.
- Fixed: valid models were marked with errors (springs on a shell's nodes or with an `EA_curve`, a body
  named like a key); renaming a body lost it in lines the editor does not know; *More* moved words to the
  end of the line; `end` without its value stopped the editor.
- *Check* no longer warns of missing 3D output when FNPF or NHFLOW writes the free surface (P 180 1).
- Fixed: in a folder with spaces in its path, as "Dropbox (Personal)", CORAL did not find the files of
  a model: *CORAL reads it*, *Check with CORAL* and the long-term runs.
- A run that CORAL stopped says why in the Run mode, not only that REEF3D stopped; a run that REEF3D
  stops at its start with exit code 0 is no longer shown as done.

### The Sea look's water under a high sun, as it was

- The sea has its lighter turquoise and blue back under a high sun. Since the change for a high sun
  (below) it was darker and bluer there. Sand, decks and boats still keep their shape in that light,
  and the *Harbour* look's water stays as it is.

### The input check: fewer false alarms

- *Check* no longer flags `N 48 2` (FNPF: the time step from the stability limit of the grid), and the
  Guided tab keeps the Courant number `N 47` with it.
- Fixed: the last command in REEF3D's reader was taken to need one value too many: `Z 40 1` (every
  case with REEF3D::CORAL) in earlier versions, `Z 50 1` since; in DIVEMesh `W 40`.
- The set-up knows the newer choices of 22 more commands, by name, and *Check* no longer flags them:
  the semi-implicit NHFLOW (`A 510 11` to `13`), theta-Robin in FNPF (`A 310 5`), the one-step
  schemes of CFD (`N 40 5`, `6`), `A 221 2`, `A 350 5`, `A 550 5`, `B 77 3` and `4`, `X 14 11`,
  `X 15 10` and `11` and others. `A 221 0` and `1` are described as REEF3D has them now.

### Films: a logo, and shots with their own captions and colours

- *View → Captions* puts a **logo** in a corner of films and saved images: REEF3D's, LAGOON's or a
  picture file, in any size, on a light plate or without. The time and the colour bars keep clear
  of it. Scripts: `session.set_captions(logo="REEF3D")`.
- *View → Shots*: a shot can have **captions of its own** (*Captions...*) and keep the **colours** the
  3D view has now (*Colours as now*): which items are ticked, by what they are coloured, and the
  settings of the Sea and Harbour looks. One film goes from the realistic water to the speed of the
  water and on to how far the armour has moved. Scripts: `session.add_shot(..., shows="now",
  captions={"title": ...})`.
- Fixed: a recorded script lost settings of the captions that were switched off.

### Waves go on evenly on coarse grids, too

- Sea and Harbour looks: between the points of its grid the water is drawn curved, not as flat
  triangles, where cells are large for the waves. Steep fronts ran over one cell and crept over the
  next; now their speed changes from picture to picture by a quarter to a third of that (2 to 6 m
  cells, waves of 8 m). At the grid's points nothing changes.
- Fixed: runs without a run log were taken to have evenly spaced outputs, though REEF3D writes them at
  the first time step past each interval: waves jerked between them. LAGOON now reads the time in each
  file (`P 16 1`, on by default) of up to 5000 outputs.

### Overturning crests

- *View → Sea and Harbour look… → Overturning crests*: where a front of NHFLOW, FNPF or SFLOW breaks
  and is steep and high enough, water leaves its top, falls ahead of it, tears and comes down in white
  water, and the front under it is hollow. Place, time, height and direction are those of the results;
  the sheet is drawn. Off by itself. Scripts: `session.set_sea_look(lips=True)`.
- Fixed: rollers seen from lower than their crest had flat turquoise bands: the underside of the heap
  was drawn as the deep seen from below.
- Fixed: a pale band along the domain's side where a trough lay there: one looked under the flat sea
  around it.

### Waves of the wind with real height

- New slider *Wind waves* in *View → Sea and Harbour look…* (0 to 300 cm significant height): waves
  too short for the run's grid, drawn on its water with their heights, not only as a tilt of the
  light. They are lower where the run's own waves are, as behind a breakwater, and in shallow water.
  Off by itself; the results do not change. Scripts: `session.set_sea_look(wind_waves=1.2)`.

### Turbo as a colour map of its own

- New colour map `turbo`: Google's Turbo whole, from near-black blue through green to dark red, as in
  matplotlib. `rainbow` stays as it is (Turbo without its darkest ends, yellow and orange wider).
  Scripts that name `turbo` now get this one, not `rainbow`; saved sessions keep the `rainbow` they
  hold.

### Weirs, gates, culverts, plants, water quality and the subgrid in the set-up

- *Structures › Weirs, gates, culverts and pumps*: SFLOW's hydraulic structures (`structures.dat`,
  A 238) drawn in the 2D view or added, with their values in a form: weirs and dams that breach,
  gates, bridges, culverts, pumps. Levels start from the still water and the bed.
- *Structures › Vegetation*: patches of plants for SFLOW and NHFLOW (`vegetation.dat`, A 239).
- *Modules › Water quality and mud*: substances, temperature, oxygen, bacteria and mud for SFLOW
  (`transport.dat`, A 245).
- *Bed and terrain › Subgrid bathymetry*: `subgrid-topo.asc` from `geo.dat` (A 237).
- They are shown in the set-up's 2D and 3D view, and *Check* finds what REEF3D would stop at. Files
  written by hand are read, and keep their comments. Scripts: `session.block_file`,
  `session.set_block_file`, `session.make_subgrid`.
- 52 newer commands of REEF3D are in the editor and the Guided tab, among them the NetCDF output
  (P 17) and the device (N 60); A 231 and A 232 have their new defaults.

### CFD's foam looks like foam, and settings of the Sea look answer at once

- White water on CFD's surface is drawn anew: heaps of bubbles where it is thick, webs of three sizes
  that grow faint where it thins out, milky water under it, soft light in it. It was flat white flakes
  with hard edges, and flat white round the legs of a structure. On a steep front it is laid on from
  ahead and from the side: no more long hair down the face of a breaker.
- A CFD domain in the open sea no longer shows its bed as a slab with straight edges: deep down it goes
  over into the dark of the sea. *Background ocean* off shows all of it, as before.
- Fixed: a setting of *View → Sea and Harbour look…* changed while the white water was being made was
  lost; the picture showed the setting before. What is made for the old one is now given up.
- Another setting makes other foam from the water already read: every output was read and worked
  through again, and playing crawled after each change. Playing waits one second for it, not five.
- Spray: another *Spray strength* throws only the spray again, on several cores; the foam under it and
  the places it comes from are kept. While playing, foam and spray of the next outputs are made ahead
  and come with their waves.
- Fixed: playing a run whose frames are read ahead (CFD's free surface, slices) held itself to the
  slowest pace it once had, some 4 frames a second with every frame ready: it measured how fast it
  played, not how fast frames can be read.

### Foam under control, for CFD too

- *White water* (none, light, medium, heavy) is now a setting of CFD's free surface as well; it was
  always "medium", and nothing in the window could change it.
- New sliders in *View → Sea and Harbour look…*, for every solver: *Foam*, how much of the white is
  drawn (0 to 200 %), and *Foam lasts*, how long it stays after a crest broke (0 to 300 %). Spray has
  its own. Scripts: `session.set_sea_look(foam=0.5, foam_life=0.3)`.
- Fixed: foam on CFD's surface was combed into long hair and whorls that the flow does not have: its
  pattern was a few cells wide and carried through the shear of the breaker for seconds. It goes with
  the height of the waves now and is taken anew sooner.
- Fixed: with *Wet shore* off the foam did not know the height of the waves and shrank to a speckle of
  tiny tiles. Whitecaps round a CFD domain go with the height of its waves, too.
- No rollers are heaped on CFD's surface, which folds over by itself where it breaks.

### A turbine from OpenFAST keeps AeroDyn's blade element momentum options

- A rotor imported from OpenFAST takes AeroDyn's BEM_Mod, Skew_Mod (SkewMod of AeroDyn 15), AIDrag,
  TIDrag, TipLoss, HubLoss and TanInd into CORAL's rotor: with BEM_Mod 1 the skew correction leaves
  out the tip loss (`skew_no_loss`, REEF3D patch 0301), with AIDrag off the drag stays out of the
  induction (`no_drag_induction`). The r-test's turbines (BEM_Mod 1, no drag in the induction) are
  then modelled as OpenFAST has them; before, CORAL's defaults (BEM_Mod 2, drag in the induction)
  were used. *Skewed wake*, *Skew correction × tip loss* and *Drag in the induction* in the rotor's
  form; the import's note names what was taken.
- A jacket imported from OpenFAST keeps HydroDyn's conventions (REEF3D patches of 26 Dec 2026): the
  waves' dynamic pressure on the members' end faces (AxCp; CORAL's `end_pressure`), the loads only up
  to the still water level (SeaState's WaveStMod 0; `wet_to_swl`) and no buoyancy on members that
  reach into the seabed (the grouted pile stubs). The OC4 jacket's vertical wave load then follows
  OpenFAST's: std 0.151 MN against 0.154, correlation 0.998 (before 0.109 MN, -0.62). Three checks
  in the jacket's form; a jacket made in LAGOON keeps CORAL's defaults.
- The keyword forms know `skew_no_loss` on the rotor and `end_pressure`, `Cp_end` and `wet_to_swl`
  on `morison`.

### The newest REEF3D for the runs, one window for maps

- The Run mode takes the REEF3D built last, wherever it lies: in `bin` (make) or in `src/All` and
  `src/Release` (CodeLite). Before, it took the first it knew, which could be weeks old. The
  machine's card says when it was built, and in yellow when a newer build is there or the source has
  changed since. A program that was only found is no longer kept as a choice.
- *File → Export to map or GIS…* is one window with two tabs: *One item* (Google Earth, GeoTIFF,
  areas) and *Maps of the whole run* (the set for QGIS and ArcGIS). Before, these were two entries.
- The Run page: no button and no label is cut off in a narrow window.
- Validation, *Run-up of a solitary wave*: run as the law is derived, for long waves without friction
  (`A 520 0`, `A 519 0`), and it agrees within 1 %. The 11 % too little of before were 4 % of
  REEF3D's 1 mm dry depth, 1 % of friction and 6 % of what the law leaves out, the vertical motion.
- *Solitary wave* on a slope (NHFLOW): the dry depth `A 544` follows the wave's height, up to
  REEF3D's 1 mm.
- *Waves on a pile* (NHFLOW) refines the grid around the pile and is coarser elsewhere, as the waves
  need it: 12 cells across a slender pile as before with a quarter of the cells, 24 across a large
  one. For a large pile the set-up tells the force of diffraction theory instead of Morison's, and when the
  waves the pile sends out are back from the sides.
- Validation, *Wave force on a large cylinder*: within 2 % of the theory instead of 9 % below it. The
  coarse grid at the cylinder took some of it, the rest were its own waves coming back from the
  flume's sides, which the theory's cylinder does not have: the force is now taken before that.

### Calm water in films that run fast

- In a film of a flood or a tide that runs many times faster than nature, ripples, foam pattern,
  whitecaps, wash and trees keep the pace they have in nature; ripples went up to
  five times as fast and made the whole water jump. The water's level, its edge and the foam's
  places still go with the run.
- Flotsam is left out of films with more than 0.3 s of the run from picture to picture: it would
  be metres further in each.

### Discharge, water balance and flooded land of many runs

- *Post-processing…* and `lagoon-post` work out the discharge through lines, water balances and the
  land that was flooded, for every run: the lines are drawn in one run and taken for all
  (`--lines CASE`), the whole domain is balanced with `--balance`.
- One table over the runs, *Discharge and flood* in the Run mode or `--table`: what the campaign varied,
  highest discharge and volume of each line, flooded area, the greatest depth and highest speed on
  it. In a campaign's *Results* these can be plotted.
- Figures for each run: the discharges, the balance, the flooded land over time, a map of its greatest
  depth; with *GIS maps* or `--gis` the maps of the whole run too.
- The case report has a part *Discharge and flood*.
- Runs without waves are looked at for flooded land unless switched off (*Never*, `--flood no`).

### Faster, and large cases in less memory

- Opening a case holds the window for a fraction of the time (5 to 10 times less in the cases
  measured): its items come into the window together, not one after the other, and nothing large
  is read while the window waits. Reloading a large case the same.
- Cases with a background map read their bed again and again, some ten times for every picture; now
  once. A surface of 4 million points: 5 s less a picture.
- Placed gauges and sections read only the part of the grid they lie in: 40 and 10 times faster
  on 4 million points, with the same values to the last digit.
- Statistics maps are worked out on all cores and in half the memory; *Export to map or GIS…* of a large
  surface ran out of memory (KMZ), and takes a fifth of it now.
- Breaking waves in the Sea look: their white water is found three times as fast.
- Without a network a background map gives up after a dozen tiles, not after every one of them.
- Tests count what is read and how often, so that none of this comes back unseen;
  `tools/benchmark_window.py` measures the window and the tools with a case of yours.

### Foam that does not blink in films

- Fixed: with outputs further apart than foam lives (a flood every 20 s), foam grew to each output
  and was gone in the picture after it. It now goes over evenly from output to output, and what is
  white in both stays. With closely spaced outputs it no longer pulses a little either.
- The foam's pattern goes slower in films that run fast; it was another one in every picture. Spray
  that would show other drops in every picture is left out there.
- Fixed: the film of water that a run leaves on dry land counted as the water's depth, so foam in
  a flooded town lived 0.4 s, as in a flume. And a river's slope counted as the height of waves.

### Dry land the same everywhere, discharge on refined grids

- A run leaves a film of water as thick as its threshold of wetting and drying on dry land (`A 244`,
  `A 544`). Discharge and water balance, sections, new statistics maps and differences, *Export to
  map* and *GIS maps of the run* now all count it as dry; before, thresholds above 1 cm made land wet.
- Discharge, balance and sections on refined surfaces that have no depth of their own (FNPF, older
  NHFLOW), and without the shift of a cell at the edges between two levels.
- Fixed: the water level at the edge of dry land. REEF3D writes a point there as the mean of water and
  land, SFLOW's dry land at any height, so the mean level of a river's section could be metres off
  (discharge and volume were right). Points at the edge now have the level of the water beside them,
  also in sections, statistics (`max_level`), differences and GIS maps. *Update* or *Compute* makes
  tables and maps that are kept anew.
- The volume through a line says how uncertain it is when the flow sets in between the first two
  outputs.

### Houses in NHFLOW and CFD runs

- *Buildings of the run as houses* draws houses that are solids too, not only those in the bed:
  walls, windows, doors, roofs, streets and people round them (`lagoonviz.core.solid_buildings`).
  Outlines cut out of the grid's cells are drawn straight, as large as before; columns through
  the whole domain get one or two floors by their size. All 60 houses of the Merewether case with
  NHFLOW are drawn, as 51 buildings: some touch on its grid of 2 m.
- Houses with wings (L, T and U shapes) have pitched roofs over each wing instead of a flat one.
- *One-click film* of a flood on land stays by the town, 20 to 50 m over the water; it flew
  100 m above it.
- A long dam along the domain's edge is not taken for a building or for the land.
- Fixed: solids with textures could not be drawn beside a ship of the same item.

### A real flood: Merewether 2007

- Fixed: a run that starts on dry ground had the ground for its still water level (22.3 m instead
  of 0 in the Merewether case). Its towns were drawn as a beach, gauges and exaggerated heights
  counted from it.
- *Buildings of the run as houses* finds them in beds as REEF3D writes them, with walls drawn out
  over two or three points: 45 of the 60 houses with cells of 2 m, none before.
- A trench along the domain's edge that takes the water out of a run is not taken for the land:
  the surroundings go on from the ground beside it.
- Inland there are drawn houses round the domain, not a port's sheds.

### GIS maps of the run

- *File → Export to map or GIS…*, tab *Maps of the whole run*, writes a set of maps at once for QGIS and ArcGIS: depth, level,
  speed, velocity and bed at the time shown or at every output, or the highest of the whole run with
  when the flood arrives and how long it stays, as GeoTIFF. For every solver, also on refined grids.
- In one GeoPackage, or as shapefiles: the area under water, divided by depth if wanted, the land
  that was flooded, contour lines of the bed, the gauges, and the discharge lines with their highest
  discharge. Scripts: `session.export_gis`.

### Fixed: Norway's NTM zones

- Northings in EPSG:5105 to 5130 count from 58° N; LAGOON left that out, so they were 6431 km
  too large. A case georeferenced in NTM by an earlier LAGOON must be placed again; with
  coordinates typed from a Norwegian map it is now where it belongs.

### Discharge and water balance after the run

- *Discharge* in the view's bar: a line drawn across a river, a breach or a harbour mouth, and what
  flows through it at every output, with the volume that has passed, the wetted area, the mean
  level and velocity, and the parts either way. For every solver: SFLOW from its surface, CFD, NHFLOW
  and FNPF from the 3D output, on σ, stretched and curvilinear grids; without a 3D output an
  estimate from the surface, which is said.
- *Add → Water balance of an area…*: what flows in through its sides, the volume in it, and what is
  unaccounted for: rain, seepage, a source, or water that the run lost.
- An arrow shows where the discharge is positive; two runs can be compared through the same line.
  Scripts: `session.add_discharge`, `session.add_balance`.

### A guided first run

- *Help → First run…*, offered once when LAGOON starts for the first time: a strip above the view
  leads from a small case (a dam break against a column, or waves in a flume) through set-up, run and
  results to a figure, in about five minutes. It follows what is there, so steps done by hand count;
  it says what to do when REEF3D is not found or the run fails.
- Fixed: a case set up in LAGOON and then run had no water, bed or gauges in the results until it
  was opened again. They are there now with *Open in Results*, *Reload* and while a run is followed,
  and in a session saved before the run.

### Results on the real map

- *File → Export to map or GIS…*, tab *One item*: water, bed, highest depths, bed changes or the difference of two runs
  for Google Earth (KMZ, with the colour bar; outputs over the run on the time slider), as GeoTIFF
  (the values, for QGIS and ArcGIS, with LAGOON's colours for QGIS) or as polygons in GeoJSON
  (classes of a value, or the outline of the flooded area, with their size in m²). Turned models,
  other coordinate systems and the vertical datum are taken care of. Scripts: `session.export_map`.
- Fixed: a statistics map took the run's times away where these come from the run log (P 182): the
  timeline went by output numbers, so that 20 s showed output 20.

### A case on another computer: hardened

- A lost connection is made again by itself, and the frame asked for still comes: the line
  broke, the laptop slept, the server there was stopped or stands still. Before, every new
  frame failed until *Reload case*, and a server that stood still was waited for without end.
- The window is not held up: opening, reloading and following a case there, and a session that
  has one, go on in the background; what is shown stays until the new is there. Before, the
  window stood still for up to 10 s every few seconds when the computer did not answer.
- LAGOON can always be quit, and *Cancel* while it connects stops ssh at once.
- A password, a second factor or a key's passphrase is asked for in LAGOON, so it works when
  started from the Dock too. An unknown computer is trusted only when you say so.
- Nothing is left on the cluster: the server ends when it hears nothing for five minutes, and
  the processes that cut volumes end with it, also when it is killed.
- A run that was replaced in its folder meanwhile is noticed; the numbers of its outputs
  would have shown other frames.
- It says how to install LAGOON there, with commands that work (`uv tool install lagoon-viz`
  did not: it is not on PyPI yet), and why a connection ended (too much memory, a hung shell).
- `$SCRATCH` and `~somebody` in addresses; input files that differ only in capitals or have odd
  names no longer keep a case from opening; the input files are sent packed.
- The LAGOON on the other computer must be updated with this one.
### Gauges and sections after the run

- Time series where the run had no gauge: *Gauges* in the view's bar, click the places, and LAGOON
  reads them from the outputs, for every solver: surface elevation, velocity, water depth and the
  other variables; in a 3D output also velocity and pressure at a height in the water. In the
  Probe window *Over time* does it for the point probed.
- *Section*: a line drawn on the result, with the water over its bed, the depth and the velocity
  along and across it at every time, and the lowest and highest over the run.
- *Plot: over time* shows a line at all times in one picture, place against time: how fast waves
  run and what is reflected. Also for REEF3D's own free surface lines.
- Placed gauges are kept in the format of REEF3D's wave gauges, so wave analysis, measured data,
  figures and campaigns take them. Scripts: `session.add_gauges`, `session.add_section`.
- Fixed: a free surface written at an interval of its own (P 182) was shown at wrong times when
  the run left no run log.

### Streets of flooded towns

- *Streets between them*, with the buildings of the run as houses: carriageways, kerbs, paving,
  courtyards and street lamps between the blocks, found from where the buildings stand
  (`lagoonviz.core.streets`). Drawn on the bed only; `session.set_sea_look(streets=False)` for
  the buildings alone. Cars park at the kerbs and trees keep off.
- Fixed: the bed came through the walls of corner buildings that stand at an angle to the grid.

### Buildings of flooded towns

- *Buildings of the run as houses* (Sea and Harbour looks, group *Flood, people and cars*): the
  blocks in a flood model's bed are drawn with windows, doors and roofs, brick, plaster, shops and
  halls, with lit rooms at night, silt up to the highest water and snow on the roofs. Their walls
  stand and end where the run's do (`lagoonviz.core.buildings`,
  `session.set_sea_look(buildings=True)`).
- Drawn trees and houses keep off the buildings of the run, and the land beyond the domain goes on
  from the ground beside a building at its edge, not from its roof.

### The difference of two runs

- *Add → Difference of two runs…*: one case minus another as a map, at the time shown or of the
  highest depths, velocities, wave heights and arrival times over the whole run. Water level,
  depth, velocity, bed and every other variable both have, and what only one of them floods. The
  runs may have other grids, output times and solvers, CFD too.
- In numbers: mean, rms, highest and lowest with their places, flooded areas; at every output as a
  CSV file. Scripts: `session.add_difference`, `session.difference_numbers`.
- Gauges and sections of two runs in one plot (*Compare with*), the second dashed, with bias and
  RMSE.
- Fixed: the elevation `eta` and `Fifsf` of 2D flumes written by FNPF until late 2026 are half of
  what they were; LAGOON shows them whole. Wave heights (Hs maps) of such runs were half too.
- Fixed: another run's gauge file as *Measured file* had its list of places read as values.

### Cases in full UTM coordinates, exaggerated heights

- A case far from (0, 0) looks as one near it, in every look: LAGOON counts its coordinates from a
  round number near the domain, and undoes what single precision did to an evenly spaced grid
  (steps of 0.5 m in a northing). The set-up's files, the probe, tables, figures from the top and
  what is drawn in the 2D view stay in UTM (`lagoonviz.core.data.origin`, guide *Maps*). Stores
  made from such cases keep REEF3D's own coordinates.
- People, parked cars, trees and houses are where they would be without a vertical exaggeration,
  on the ground as it is drawn; before, a slope drawn too steep had none.

### The wind's drag on the towers of turbines

- An idling or operating rotor in the wind now puts the wind's drag on its tower too (CORAL's
  `wind_drag`, REEF3D patch 0290): on the monopile's, the floater's and the jacket's tower, with the
  tower's diameters and *Tower drag Cd* (1; from OpenFAST AeroDyn's TwrCd, 0 when TwrAero is off).
  Against OpenFAST it was 20 kN at the tower base of the OC4 semi at 8 m/s, its mean surge 0.2 m
  short (CORAL validation 87).

### A high sun in the natural looks

- With the sun high up everything level got twice the light and ran into one flat bright tone. The
  3D view now stops down for it as a camera does, with darker darks: all looks from *Sea* to
  *Diorama*. The looks' own suns, low suns and dusk are as they were.
- The Harbour look at noon: ripples draw a net of light on a shallow bed. In both looks the sun's
  glitter seen from high up no longer lies on the water as white scratches.
- Bodies with a colour chosen for them are painted in it. They were bare steel that mirrored the
  sky: white boats came out lilac.
- Fixed: bright blue flakes on the sea where the sun is mirrored: wet sand shines, and so did
  the sand still under water, up through the sea.
- Fixed: dark patches in wave troughs with the *Background ocean* on, where the coast makes a long
  shallow bay (Schilksee): the sea beyond the domain lay over the results.
- Fixed: water one sees through threw a shadow on the bed, a dark patch over deep water under a
  high sun (*Open ocean*, *Wave flume*, *Diorama*).

### Solitary waves in FNPF

- The *Solitary wave* scenario runs with FNPF too, on a level flume or up a slope. It needs a REEF3D
  later than 24 December 2026, whose solitary waves (`B 92 9`, `10`) have a velocity potential.
- The input check says so, and warns of the relaxation beach `B 99 1` behind such a wave and of a
  length in `B 91` that is not the wave's own: in FNPF both spoil it.

### Smooth films of CFD, and clearer settings for them

- Hardened on runs with outputs every 0.01 - 0.02 s, most of them left out and drawn again:
  - Water that hits a wall or a pile between two outputs, and what is thrown up there, no
    longer comes out crumpled: in a 3D dam break the surface was 4.6 times as rough as
    REEF3D's and is now as smooth (a thin 2D jet: 4.2, now 2.2), and 10 - 20 % nearer to it.
  - The free surface REEF3D writes itself (`P 180`), which runs without refinement open with,
    moves too; it stayed at its outputs (`lagoonviz.core.data.surface_between`).
  - The speed on the surface of waves no longer goes down and up from output to output: the
    velocity turns and keeps its length on the way.
- CFD's free surface moves between the outputs too, in smooth films and playing, with
  iso-surfaces, iso-volumes, slices and streamlines of any volume
  (`lagoonviz.core.data.volume_between`): the level set, the velocity and the other variables go with
  the flow from the output before and the one after, and the surface is cut there. Jets and
  splashes fly on where mixing two outputs would fade them. Also with mesh refinement, from
  LAGOON stores, for VOF-PLIC and on remote machines. Left out of real runs, every second output
  came back to within 0.1 - 0.7 cells, where the surface held from output to output was 2 - 6
  cells off.
- *File > Export animation*: *Motion* is a plain choice now, *One picture per output* or
  *Smooth*, with the film's speed in words or as a number and its length, which go together;
  only the settings that count are shown. What limits a smooth film is said before it is drawn:
  too few outputs for the waves (with the `P 30` that would do), or why there can be none. The
  dialog keeps the settings of the last film, and the progress says how long it still takes.
- Timeline: the button says *Smooth*, with a menu of speeds in words.

### More like nature: the Sea and Harbour looks

- **Clouds with volume:** they stand in space, with lit sides and grey bases, and throw their
  shadows on land and sea (`set_sea_look(cloud_shadows=False)` for none).
- **Light on the land:** mountains shade valleys, fjords and what stands there; houses, trees
  and rocks near the camera throw shadows too (`lagoonviz.core.land_light`). The Sea look's sun
  is stronger against the light of the sky.
- **Ground that stays sharp from near:** rock with joints and lichen, heath, grass, and forests
  of single crowns on slopes far off (`lagoonviz.core.ground`).
- **Trees** with trunk, limbs, twigs and leaves: spruces, birches, broadleaf trees, pines,
  junipers and willows (`lagoonviz.core.trees`), the sun through their leaves; **woods of
  single trees** out to some kilometres instead of a texture. The camera decides which are
  drawn and how finely (`lagoonviz.render.groves`); the finer trees fade in leaf by leaf.
- **Wind in the trees:** they sway and their leaves move with the run's time, in films and while
  it plays (`set_sea_look(wind=False)` for none).
- The land drawn beyond the domain joins the run's bed without a seam, and long shadows fade out
  where the shadow map ends.
- **Houses** with boards, windows in frames, doors and chimneys, turned any way; on the skerries
  cabins, wind-bent pines, junipers and boulders; foam where the sea beyond the domain meets
  rock.
- **Time of day:** *View → Sun and sky... → Time of day*, `session.set_time_of_day`: the sun, the
  sky, the light and the lamps of an hour of a day at the case's latitude, from dawn to night;
  in films it stands still, goes on to another hour or with the run's seconds
  (`lagoonviz.core.daytime`).
- **Yachts** drawn anew: hulls with proper lines, cockpit, coachroof, rigging, covers, fenders,
  in ten colours; simpler ones far off (`lagoonviz.core.yachts`). The same boats in a static item
  no longer stick out of them.
- **Water from near** has finer ripples; piles and jetties are weathered timber, stones are rock.
- **The shore:** the water ends where the ground comes out of it, not in the grid's steps; sand
  and walls are wet where the run's water has been and dry in time (`lagoonviz.core.shoreline`,
  `lagoonviz.render.wetness`; `set_sea_look(wet=False)` for none).
- **Breakers from near:** white water heaped on the front of breaking crests, light through them
  before (`lagoonviz.core.rollers`; `rollers=False` for none).
- **Weather:** a sky *Storm*, rain with its rings on the water, mist, foam streaks and whitecaps
  along the wind (drawn); **seasons:** autumn colours, snow and bare trees in winter
  (`lagoonviz.core.weather`; `set_sky("storm")`, `set_sea_look(rain=, mist=, season=)`).
- **Floods on land:** muddy water, silt lines on walls, flotsam that drifts with the run's
  velocity (`lagoonviz.core.debris`), the water's depth in colours with a bar
  (`set_sea_look(mud=, debris=, depths=)`).
- **People and parked cars** for scale, where the run stays dry (`lagoonviz.core.crowd`,
  `lagoonviz.core.figures`; `set_sea_look(people=, cars=)`).
- **One-click film:** *File > One-click film...*, *Suggest shots* in *View > Shots for films...*,
  `session.suggest_shots()`: shots found from the results (`lagoonviz.core.auto_film`).
- **Camera look:** contrast, crispness and glow of a photograph (`set_sea_look(camera=False)` for
  none).
- **Hardened:** the rollers are white water that tumbles down the front of a crest only, steady
  from picture to picture and across the outputs; a crest starts to break in patches that join
  and does not turn white at once; a breaker that stands goes no way. Outputs
  without water (some runs begin with them) no longer stop the Sea look, turn its white water off
  or lose the still water level; without `wetdry` the water's depth `WL` says where it is dry.
  The one-click film looks for a low view with water before it, and keeps the largest wave away
  from the end of the run.

### A rough sea that looks like one

- *Rough* sky in the Sea look: clouds with a body, marched through on the GPU
  (`lagoonviz.render.cloudscape`), and the light that comes through them.
- The background ocean has the waves of the run's own irregular sea, added up from the
  components in `REEF3D_Log-Wave` (`lagoonviz.core.data.sea_waves`); they used to die out.
- *Whitecaps*, *Weathered paint* (plates, joints, dirt, rust, wet decks, glass; by the names
  of an STL's solids) and *Film camera* (contrast, glow, grain) in *View → Sea and Harbour look...* and
  `session.set_sea_look(whitecaps=1, weathering=True, lens=True)`.
- The blades of a CORAL rotor flap as computed (`<rotor>_coning`, `_disc_fwd`, `_disc_left`),
  and are light from above, with painted tips.

### Helicopters on deck, and bodies in their own colours

- The rotors of CORAL's helicopters (`heli_rotor`) turn in the 3D view and in films, and in
  the Sea look their jets blow spray off the deck and up from the sea, by the velocities and
  the share on the deck that CORAL computed (`lagoonviz.core.coral.rotors`,
  `lagoonviz.render.rotorwash`). *Rotor wash* in *View → Sea and Harbour look...* switches it off.
- Bodies with a surface from `shape ... stl` in `coral.txt` are drawn in the colours in the
  names of the STL's solids (`solid windows #16222a`), with sharp edges and round round parts;
  the solver's own hull inside is not drawn too (`lagoonviz.core.coral.shapes`).
- CORAL's time series (`# t ship_x ...`) are read with their names.

### More of a run in the LAGOON store (format 0.6)

What REEF3D wrote as VTK files with `P 18 1` all the same now goes into its store, and
LAGOON reads it there:

- SFLOW on curvilinear grids with refinement or blocks (`G 50` with `G 1`, `G 50 1`): the
  AMR surface with each place drawn once, and the bed of all blocks.
- A tank that is shaken or tilted (`B 180` - `B 183`, `B 192`): the store keeps the grid at
  rest and a motion per output (SPEC 2.4); the volume, its iso-surfaces, slices and
  streamlines are drawn where the tank is.
- SEASTATE's maps and refined patches (`REEF3D_SEASTATE.lagoon`), with the vectors LAGOON
  makes from them.
- *Maxima of the run*, new: SFLOW's `P 112` (highest water and its time, depth, speed, how
  long and when flooded) of all blocks, and *Tidal statistics*: NHFLOW's `P 160`. In the
  scene, switched off. Drawn cell by cell in the cell's own value.
- CFD's free surface at its own outputs (`P 180`): a run without refinement opens with it,
  read instead of cut from the volume, and at every output of it.

### White water, rivers and cameras that go along

- **White water in rapids:** standing waves and hydraulic jumps, which REEF3D does not flag as
  breaking, get foam and a little spray, estimated from the surface flow
  (`lagoonviz.core.rapids`). On by itself in the Sea and Harbour looks;
  `set_sea_look(rapids=False)` for the picture as before.
- **The foam's pattern drifts with the water** instead of staying where it is while the water
  runs through it.
- **Breakers that stand stay where they are:** they were drawn along with the water's speed
  between two outputs, a metre to and fro with outputs every half second. How a crest moves is
  now read from the two surfaces.
- **Cameras that go with a body:** behind it, beside it, on board, or as the view is, in shots
  (*Goes with*), in the 3D view (*View → Go with a body*) and in films
  (`session.follow_body`, `add_shot(follow=)`).
- **Bodies moved by a file:** *Add → Moving body from a file*, a table of time, place and angles
  with LAGOON's kayak or your own STL (`session.add_moving_body`). Not part of the simulation.
- **Loose stones on steep banks**, drawn, off by itself (`set_sea_look(rubble=True)`).

### Coupled FNPF–CFD cases

- *File → New coupled case…* puts a CFD or NHFLOW box into the waves of an FNPF case: drag it in
  the sketch, LAGOON writes both sets of input files and says what does not fit.
- The Run mode runs a coupled case as one card: the grids of all models, then all of them in
  one `mpirun`. Its progress and gauge are those of the CFD.
- Opening the folder of a coupled run opens all its models.

### Campaigns that look for a goal

- *Goal…* in the campaign dialog: say what is looked for, such as the lowest crest that lets
  less than a tenth of the wave through, or the period of the largest heave. LAGOON chooses the
  runs one after another and says what it has found.

### A smarter queue

- *Schedule…* starts runs at a set time or only at night; *Not before…* does it for one run.
- *End it once it has settled* ends a run when its gauges and forces no longer change.
- *Go on…* takes a run further than planned, from where it ended or was stopped. REEF3D saves
  its state at the end of single runs for this (`P 48`), also when it is stopped.
- The input check no longer refuses the optional second value of `P 48`.

### Case report

- *File → Case report…* and *Report…* in the Run mode write a case as a Word or PDF file:
  sketch, settings in plain words, input check, the run and its main results. In a terminal:
  `lagoon-report`.

### Floating bodies and scour as scenarios

- Three more scenarios: a decay test of a floating box, a moored floating box in waves, and
  the scour around a pier.
- A campaign's results know a floating body's motions: amplitudes, and of a decay test the
  natural period and the damping ratio. (The heave was meant to be among the numbers a table
  starts with, but never came.)
- *Suggested* in the campaign dialog: the response curve of a floating box, the transmission
  of a breakwater over its crest height, and others.

### Validation library

- *Validation…* in the Run mode runs cases with a known answer, theory and measurements, and
  says how far REEF3D is from it, with the curves on each other.
- Two validations beside each other show what a change of REEF3D has moved.
- Cases of one's own with measured data are read from a folder.

### Grid studies

- *Grid study…* runs a case on three grids or more. Its results give the observed order of
  convergence, the value without grid error and the uncertainty of the finest grid.
- The cell size of the whole grid (`dx`) can vary in any campaign, also of cases without a
  scenario.

### Fixed

- The *Dam break* scenario in CFD could run away as the water hits the wall: its time step is
  smaller now (`N 47 0.1`, as in REEF3D's tutorial).
- A case with a map of the run (*Maxima of the run*, *Tidal statistics*) was named after the
  map when it was opened.
- Fetching sea data in the *Sea* tab and making `geo.dat` could, rarely, freeze the window for
  good just as the job ended.

### Simpler set-up pages

- All settings at the levels *Basic* and *Standard* have plain words, with units and names for
  their values: 471 instead of 45. 825 that hardly any case uses are at *Expert* now.
- Settings that do not count with the others are left out (*show* brings them back); one in the
  file that has no effect is dimmed and says why.
- *Find a setting* searches the plain words first. Tables have their columns in words.

### More scenarios

- *File → New case from a scenario…* has ten more: irregular waves, a solitary wave, waves on
  a beach, on a pile and on a breakwater, a channel with a pier, a weir or a groyne, a river
  reach and a dam break, each with the solvers that suit it. All can vary in campaigns.
- The dialog only asks the values that count with the others.

### Mesh refinement in the set-up

- *Domain and grid › Mesh refinement* sets the levels (G 1), adds and draws boxes (G 10; in
  CFD G 15 with heights) and lists each level's cell size and cells before the run.
- The 3D view and the sketch show the refined tiles of every level as REEF3D lays them out,
  for SFLOW, FNPF, NHFLOW, SEASTATE and CFD (also G 11, G 16, stretched and curvilinear
  grids); before, the sketch had only the boxes, and nothing for CFD.
- The input check warns of boxes the solver does not read or that refine nothing.
- In a script: `session.add_refinement_box`.

### Results, real surroundings, night, ship waves and shots in the Sea and Harbour looks

- **Results on the realistic water:** a tint by the free surface's variable, contour lines,
  mooring lines by tension, and arrows with the water's force on floating bodies, from the
  run's own records (`set_sea_look(results=, lines=, loads=, forces=)`).
- **Shots:** *View → Shots for films...*, `session.add_shot`, `lagoon-render --shots`: a film cut
  from several cameras, each with its part of the run, its speed, a move and fades.
- **Evening and night** in *Sun and sky...*: afterglow, moon and stars, lamps on terminals,
  cranes, ships and streets, lit windows, their streaks on the water. *Moving clouds* in films.
- **Ship waves** that the grid is too coarse for, from linear theory
  (`lagoonviz.core.ship_waves`). Drawn: heights, plots and forces stay as they are.
- **Yachts, wind turbines and fish cages** in place of small hulls, on piles and floaters, and
  for floating rings (`lagoonviz.core.craft`; *Drawn as* in Properties).
- **Mountains** behind the coast, 0 to 1500 m, as in Norway: rock, spruce, snow and wooden houses,
  with fjords and ridges out to 15 km (`lagoonviz.core.mountains`, `set_sea_look(mountains=)`).
- **Skerries** in front of the coast, with a lighthouse, clear of the domain and its waves
  (`lagoonviz.core.skerries`, `set_sea_look(skerries=True)`). The land beyond the domain now goes
  on under water, so its shore has no steps when seen from above.
- **Surroundings from maps** for a case with a georeference: OpenStreetMap's water, woods, roads
  and buildings, Copernicus' heights (`lagoonviz.core.surroundings`), kept in the cache.
- *Sea and Harbour look...* shows its settings in groups.

### The large files in parts

- `core/session.py`, `gui/main_window.py`, `render/scene3d.py` and `core/data/reef3d.py` (2,200
  to 4,200 lines each) are split by subject (docs/architecture.md). Nothing behaves
  differently, and everything is imported from where it was.

### Sections in the looks' menu

- *View → Viewport look* has a bold header for each section: LAGOON's plain looks, its
  natural water, and Blender's looks, which now stand apart from *Harbour* by a separator.

### The Harbour look

- A new viewport look, *Harbour*, after the ray-traced film of CORAL validation 70 (Hamburg):
  low sun in haze, river water with long mirror images, weathered surfaces, film tones. For
  the 3D view, saved images and films (`--style harbour`), on LAGOON's own renderer.
- Surroundings around the results (`lagoonviz.core.scenery`): land beyond the domain, trees and
  houses, ships with deck and cargo in place of long hulls (a body's *Ships drawn as*), quays
  with a container terminal (`session.add_quay`, or clicked in the 2D view). Drawn, not
  computed; the ships move as REEF3D has them.
- *View → Sea and Harbour look...* (was *Sea look...*) has all of it; `set_sea_look` takes `land`,
  `trees`, `houses` and `film`. Trees and houses are switched each by itself. *Land beyond the domain* makes a coast in the Sea look too; each of the
  two looks keeps its own.

### Captions

- *View → Captions...* and `session.set_captions`: a title, a line under it, a note and numbers
  of the run that go with the time, on films and saved images (`lagoonviz.core.captions`).
- REEF3D::CORAL's output (`REEF3D_CORAL/*.dat`: motions, line tensions, fenders) is read as time
  series, for plots, statistics and captions.
- Drawing a line in the 2D view: a click on the last point ends it also when the mouse
  trembles by a pixel (it moved the point before).

### Post-processing of wave tank runs, in a batch

- After every run of the Run mode (*Post-processing…*), or for any number of cases with
  the new command `lagoon-post`: wave spectra, reflection, spurious waves, the height lost
  along the tank, and pictures of the 3D view at given times, into the case's
  `LAGOON_Post` folder (`lagoonviz.core.nwt`, `lagoonviz.core.tank`).
- Regular waves: reflection from the first harmonic at all gauges, the free (spurious)
  second harmonic told from the bound one. Irregular: Mansard and Funke, and the free long
  waves told from those bound to the wave groups, beside second-order theory.
- The gauges are chosen from the case: those in front of a floating body, structure or
  slope, without dead ones. Waves on a current and in a ship's frame are fitted with their
  own lengths. Kr comes with a spread, and no number is given when the gauges do not show
  one incident and one reflected wave; the notes say why, and which gauges would do.
- *Wave tanks* in the Run mode: a row of numbers per run, saved as Excel or CSV. *Add
  results…* takes cases that ran elsewhere. One post-processing at a time for all windows,
  at a low priority, ended after an hour.
- `lagoon-post --new` does only what is new since the last time, `--jobs` several cases at
  once; one case that fails does not stop the others.
- Campaign results: the reflection comes from the same analysis; new numbers are Kr's
  spread, the free second harmonic, the free long waves and the height lost.

### Smooth films and playing, between the outputs

- *Smooth* on the timeline (the wave button) and in *Export animation*, `--smooth` in
  `lagoon-render`, `smooth_times` and `write_movie(..., smooth=True)` in scripts: pictures
  between the outputs, at the real speed, slow motion or faster, from the outputs a run has.
- The water goes on by REEF3D's surface velocity (`lagoonviz.core.data.between`), so crests
  keep their height; boats, stones, lines, nets and cuts across the volume move on a curve
  through the outputs; foam goes over from one output to the next, and the Sea look's spray
  flies at its true speed. CFD's free surface, cut anew at every output, stays as it was.
- Only drawn, not computed: plots, values and probes stay with the outputs, and a pause
  shows the nearest one. LAGOON says when the outputs are too far apart for the waves.
- The speed begins at what suits the run (`lagoonviz.core.playback.fitting_speed`): runs with
  outputs minutes or hours apart stood still at the real speed, short ones were over at once.
- Playing no longer hangs: a picture that got lost is asked for again, white water that
  takes long comes later, an error at a picture is logged and playing goes on. The status
  bar says what playing waits for.
- White water no longer stops when outputs lie minutes apart (it is carried back from the
  output after, and was carried by a negative reach), and none of it is cut off in between.

### The results of a campaign

- *Results* on the Run page: a row per run with its parameters and the numbers chosen
  (wave heights, reflection, forces, run-up, motions, any statistic of any time series),
  filled as the runs finish, and a plot of them against the parameters
  (`lagoonviz.core.campaign_results`). Formulas, Excel, CSV and figures.
- **Wave analysis, Reflection: wrong coefficients for regular waves and short records.**
  With gauges some wavelengths apart and a few periods, Kr came out anywhere between 0.5
  and more than 1 for waves without any reflection. Such records are refused now, and
  *Regular waves, period* takes the reflection at the period (`waves.regular_reflection`).
- Runs that vary B 93, B 91 or W 10 are named H, T, L, Q.
- Buttons that are switched on or cannot be used look so in LAGOON's own theme.

### Campaigns: many runs from one case

- *New campaign…* in the Run mode (*Campaign…* in *Ready to run?*): a case and a table of
  parameters make the runs, a folder each, and queue them (`lagoonviz.core.campaigns`).
- Parameters of the scenario a case was made from (wave height, period, depth, discharge,
  resolution, solver …) set each run up anew: the grid, zones, gauges and simulated time
  follow; what was changed by hand is kept. Or any number of ctrl.txt and control.txt.
- The table: all combinations of values and ranges, typed, pasted from Excel, or from a
  CSV or Excel file. Every run goes through the input check before it is made.
- The Run mode shows how far each campaign is, and its runs alone.
- New cases from a scenario keep it in a comment line of ctrl.txt.
- A campaign whose last three runs failed is held instead of trying all the others; each
  campaign can be paused and go on by itself, and be stopped as a whole.
- *Add runs…* to a campaign later: it keeps its own copy of the case (`000_case`). *Open…*
  brings a campaign's folder back into the queue with the runs it still lacks.
- The folders are made aside and moved in place: a full disk, a cancelled or killed
  LAGOON leaves no half made campaign. The disk's room is looked at first.
- In the dialog: runs with more processes than the Mac has cores are said; Delete empties
  cells instead of deleting runs; closing asks before a table is lost; *Elsewhere…* for
  another disk; tables with a title line, and Excel's UTF-16 and Windows CSV files, are read.
- A queue of hundreds of waiting runs no longer keeps a core busy while a program is
  missing. The Dock icon jumps once for a campaign, not for each of its runs.

### The Run mode, hardened

- *Stop* only ever ends the run's own processes. Before, after a restart of the Mac the
  run's process number could be another program's, and that one was stopped.
- Two LAGOON windows share the queue: a run is started once, and neither window loses
  the other's changes. A damaged queue file is kept aside and the last good one read.
- A run starts with M 10, solver and grid as the files are then. One with more
  processes than the Mac has cores says so instead of failing in mpirun.
- Why a run failed, in words: diverged (velocities above N 61, NaN, the pressure
  solver), disk full, crashed, a missing library, interrupted by a restart.
- *Run again* no longer shows the numbers of the run before; a run that ended while
  LAGOON was closed has its own end time.
- Runs side by side no longer share the same cores (Open MPI ties each run to the first
  ones: on Linux two runs together took 40 s instead of 15 s).
- With a program missing, or a REEF3D started elsewhere in the folder, a run waits and
  says so. *Stop* does not wait in the window, and kills what does not end in 10 s.
- The queue is followed in a thread: the window no longer waits for a big case's check.
- New: the order by dragging or by right click, *Cores for runs* (at first the
  performance cores), *Clear* for the finished runs, the wave gauge of the selected
  run, a question before results are written over or a long run is stopped, output
  that stays where it was scrolled to, the Dock icon when a run ends.
- The tabs of hidden bottom panels no longer lie across the page.

### The Sea look: natural water in the 3D view, without Blender

- *View → Viewport look → Sea* draws the water of the REEF3D::CORAL films on the
  graphics card (`lagoonviz.render.water`): the sky and what stands over the water
  mirrored in it, the sun's glitter, light through the crests, the bed and hulls seen
  through it, and the sea on around the domain to the horizon, under a sky with
  clouds. In the 3D view, saved images, films and `lagoon-render --style sea`; no Blender
  needed. The other looks are as they were.
- New settings of a free surface: *Ripples* (small waves drawn below what the grid
  resolves; they tilt the light, the results' heights stay) and *Sea around*.
- Water and bed in their default colours are natural water and sand in this look, without
  a colour bar; a variable, map, range or colour chosen by the user is kept. Bodies in
  their default colour are painted hulls.
- Waves can be read from high above (slopes to the sun are lighter), and the sea around
  a domain with bays (a harbour, a coast) no longer lies over it. Crests that leave
  the domain run out into the sea around it.
- Clouds mirrored in rippled water have no sharp outlines any more; finer ripples from near.
- White water (`lagoonviz.render.foam_layer`): at crests REEF3D flags as breaking, along
  the waterlines of bodies, structures and stones, and in the wake of moving hulls;
  carried by the surface's velocity. New setting of a free surface: *White water*.
- A sky of its own (`lagoonviz.render.sky`): the air's scattered light by the sun's height
  and lit clouds. *View → Sun and sky...* (was *Sun...*) sets the weather: clear, fair, cloudy,
  overcast or hazy; `session.set_sky`. Light, water and path tracing follow it.
- Light on bodies, structures and land (`lagoonviz.render.solids`): wet at the waterline,
  light from the water, haze, darker corners; the shadow map covers what is seen from near.
- Spray (`lagoonviz.render.spray`) off breaking crests, where waves run into walls, piles
  and stones, and at hulls' bows, by the crest's height and the water's speed: a sheet with
  fingers that tears into streaking drops and mist, with a shader of its own; more easily at
  stones and porous structures than at walls; growing and falling over some outputs, and
  playing waits for it; as much as
  *White water* says. Foam also where water climbs a wall it cannot get past. AMR patch
  borders are not drawn on natural water.
- *View → Sea look...* (`session.set_sea_look`): the background ocean, the spray and grass on
  land on or off, and sliders for how strong the short waves on the water (to 200 %) and the spray
  (to 500 %) are;
  saved with the session. The free surface's *Sea around* and *Ripples* went there (older sessions keep
  what they had).

### CORAL: a monopile's buoyancy on its wall

- The monopile builder gives CORAL the buoyancy as the water's pressure on the
  pile's wall (*Buoyancy on the wall*, on by default; `morison ... wall_pressure
  seabed <z>`, CORAL patches 0231 and 0233): the pile stands in the soil, so the
  water does not lift it, as in HydroDyn. The water inside the pile moves with it
  but stands on the soil plug. Before, CORAL's ρgA per metre upwards lifted the
  pile by its steel's volume (the example: 0.25 MN of 8.9 MN at the mudline), or
  without the water inside by its whole volume (6.7 MN).

### CORAL: the tower base's fatigue of a turbine from OpenFAST

- A tower given as ElastoDyn's table of mass and stiffness has no wall, so its base
  was left out of the long-term fatigue. Its wall now follows from its stiffness
  and diameter (AeroDyn's tower diameter, else the tube of its mass and
  stiffness): (D⁴ − (D − 2t)⁴) π/64 = EI/E (`longterm.wall`), said with the
  results. The OC4 jacket's tower base: 32.0 mm at 5.6 m, the tube the table was
  made from.

### CORAL: long-term fatigue runs start settled

- Each sea state's run begins with CORAL's static equilibrium (*Start settled*,
  `Settings.settle`, on by default): `static thrust` with an operating rotor (its
  mean thrust, the rotor held; CORAL patch 0179), else `static`. The transient
  left out is 30 s instead of 100 s (`TRANSIENT_SETTLED`, `TRANSIENT_UNSETTLED`;
  switching it off puts 100 s back): 70 s less to run per sea state (10 % of a 10 min one).
  On the OC4 jacket at 12 m/s the tower base's damage counted from 30 s is 4 %
  above the count from 100 s (82 % without the settled start).

### The Run mode: runs on this Mac

- **Run** between *Set-up* and *Results* (Ctrl+Shift+N): the queue of runs on this
  Mac in four columns (*Waiting*, *Running*, *Done*, *Needs a look*), the Mac's cores
  as blocks, the selected run's progress, time step, warnings and output; *Stop*,
  *Retry*, *Remove*, *Show folder*, *Open in Results*. *Ready to run?* › *Run
  REEF3D* adds a case.
- The queue (`lagoonviz.core.runs`) starts the runs up to the Mac's cores, DIVEMesh
  first where the grid is missing or old; runs go on when LAGOON closes and are
  found again when it opens. REEF3D, DIVEMesh and mpirun are found or chosen once
  (*Programs…*). Progress from the run monitor's logs, or from REEF3D's output for
  FNPF.
- Tests never touch the user's queue (`LAGOON_RUNS`).

### Cases that stay on a cluster

- *File → Open case on another computer…* shows a case where it lies, on an HPC
  cluster: `user@host:/folder/of/the/case`, in scripts and on the command line
  `ssh://user@host/folder`. LAGOON starts `lagoon serve --stdio` there through the
  user's own SSH and gets the surfaces the 3D view draws, not the files: no port, no
  tunnel, nothing that runs on after the session. Free surfaces, beds, bodies and
  structures, particles, gauges, free surface lines and the set-up
  (`lagoonviz.core.remote`).
- Volumes are cut on the cluster: slices, iso-surfaces (CFD's free surface),
  iso-volumes and streamlines, probes and calculated fields; a large CFD volume in
  processes of their own there, as here.
- Frames are made small on the way without losing a bit: what did not change since
  the output before (the triangles, x and y) is not sent again, the rest is packed.
  A free surface of 1.28 million points takes 12 MB in place of 72, CFD's of
  270 000 points 7 MB in place of 17.
- The same LAGOON version is needed on both computers; it is checked. On the
  cluster neither Qt nor a GPU is loaded.
- Nothing is written there: saving the input files, a georeference or a DIVEMesh
  run of such a case is refused, and says where the case is.
- The `lagoon` command starts in `lagoonviz.__main__` (was `lagoonviz.gui.app`), so
  that `lagoon serve` runs without Qt.

### Ice floes of all solvers

- The ice floes (A 380) of REEF3D's NHFLOW, SFLOW, CFD and SEASTATE
  (`REEF3D_<SOLVER>_ICE`, in the store `nhflow_ice`, `sflow_ice`, `cfd_ice`,
  `seastate_ice`) are found and shown like those of FNPF. The set-up offers
  *Modules > Ice floes* for every solver, and A 381 0 (planar floes) is in the
  catalogue.

### The wide set-up

- In the set-up the Set-up panel takes the left half of the window, its tasks
  beside their page, and the 3D view the right half as the live sketch (*View →
  Wide set-up*, Ctrl+Shift+W, or *Wide* in the panel; on by default,
  remembered). The Scene and Properties make way and come back with the results;
  off, the panel is a side panel as before. A window closed in the wide set-up
  keeps the side panels for the next start.
- The Map tool is easy to find again: a *Map* button in the Set-up panel's top
  row, and its node is *Map and bathymetry* (was *Bathymetry from data*), no
  longer greyed while G 10 is off. A node that holds a tool is never greyed.
- The Guided page puts the tasks beside the page from 720 px wide (900 before),
  and each setting's line of help below it across the page, where it is read
  in full.

### Fixed: the window stopped when a long job ended

- Now and then LAGOON froze for good at the end of a job with a progress dialog
  (*Statistics*, the hindcast of the long-term fatigue): the job's thread took the
  dialog's connection apart while the window closed the dialog, each waiting for the
  other.

### Fixed: two validation cases were missing

- *Wave forces on a cylinder* and *Breaking wave forces on a cylinder* (REEF3D's tutorials
  11.14 and 11.15) were not in the list of *Validation…*: the files that say what they are
  compared with had been left out.

### Fixed: the wheel changed values in the Properties

- Scrolling with the mouse over a number, a choice list or a slider of a panel changed
  it: Qt gave the field the focus before LAGOON looked, so it counted as clicked into.
  Now only a field that was clicked into takes the wheel; else the panel scrolls.

### Fixed: heights missing at the south and east edges of a cut-out

- With rasterio installed, the part read of a large raster (Copernicus' land heights
  among them) could end up to a pixel short of the area's south and east edges. In a
  geo.dat of a small area (below about 600 m with 30 m pixels) land there came out as
  sea. Such a geo.dat made before should be made again.

### Fixed: shadows with the sun straight above

- The shadow map was turned against the scene, which could leave some of it without shadows.

### New cases from a scenario, the set-up in plain words, Ready to run?

- *File → New case from a scenario…*: a wave flume (FNPF, NHFLOW or CFD) or an
  open channel (NHFLOW or CFD) from a few values. LAGOON works out the wavelength
  and wave theory, the zones, the Froude number and head loss, the grid, the time
  step, the simulated time, the output size and a rough run time, says what is
  likely not meant, and writes `control.txt` and `ctrl.txt` with a comment on
  every line (`lagoonviz.core.scenarios`, `session.new_case_from_scenario`).
  DIVEMesh makes the grids of all five as they are written.
- The Guided tab names the settings a new case uses first in plain words, with a
  line of help and their units (`catalog/plain.json`); the user guide's name stays
  in the tooltip.
- *12 Ready to run?*: the input check as the Guided tab's last page, the steps to
  a run, and the command that starts REEF3D. The input check applies LAGOON's
  rules of thumb to any case with regular waves (cells per wavelength and wave
  height, zones in wavelengths, breaking, the waves' travel) or an open channel
  (Froude number, cells over the depth, time to become steady).

### A coupled run's CFD on FNPF's clock

- The CFD of a runtime-coupled FNPF-CFD run (ctrl.txt B 92 62, or B 92 61 from
  FNPF's files) counts its time from 0 where FNPF is at I 241. LAGOON showed both
  at their own times, so the CFD's wave came I 241 seconds before FNPF's. The
  case's new *Clock* (automatic) shifts the CFD's outputs, time series and free
  surface lines by I 241; *own* keeps its own times, *shifted* adds a *Time
  shift*.
- Before it starts, a run on a shifted clock shows its first output (the
  still water it starts from), and its geometry (DIVEMesh's solids, porous
  structures) is there all along: the CFD's water and the cylinder of the LWF
  cases from the first frame of a film.

### CORAL: a jacket from OpenFAST, member by member

- *Import* of an OpenFAST `.fst` whose SubDyn structure is a jacket (several
  reaction joints) makes a *Wind turbine on a jacket* given member by member
  (`Jacket.frame`, `jacket.Member`): SubDyn's circular members, NDiv and
  Craig-Bampton modes, clamped reaction joints, interface joints on the
  transition piece (ElastoDyn's platform), HydroDyn's simple coefficients, marine
  growth and filled members (`importers._subdyn_jacket`).
- The joints' fatigue of such a jacket: a sensor at every brace end on a chord,
  each joint with its own tubes, angle and chord length (`Jacket.joints`,
  `jacket_fatigue`); the long-term fatigue takes it as any jacket.
- ElastoDyn's blade file read by its columns' names (OpenFAST 3.5 on has no
  PitchAxis column: the blades' mass was taken from the flapwise stiffness); the
  water depth from the `.fst` (OpenFAST 4's WtrDpth).

### The free surface and the bed as lines in 2D side views

- A 2D case (one cell across) seen from the front, back or a side in the 2D view
  showed nothing (the strip is edge on), and in the 3D view only a hairline. The
  free surface and the bed have a new *Line in side views [px]* (0, off, by
  default): their outline drawn as a line of that width (dark blue for the water,
  dark brown for the bed) in the 2D side views, and for a 2D strip in the 3D view as
  well; never from the top. In the window, in pictures and in films
  (`DataManager.side_line`; not in path traced films).

### CORAL: long-term fatigue from a scatter diagram

- A turbine's scatter diagram of sea states (`coral_scatter.csv`, the
  *Long-term fatigue* group of the CORAL tool; `lagoonviz.core.coral.longterm`):
  a table edited in the tool, imported (Hs, Tp, probability or hours, direction,
  wind), or binned from NORA3 or ERA5 at the turbine
  (`session.coral_scatter_from_hindcast`).
- CORAL runs every sea state standalone in its own sea and wind, several at once
  in the background (`session.run_coral_longterm`), or writes the runs for a
  cluster; the damage of the tower base and a monopile's mudline (girth welds,
  D curve) and of a jacket's joints (Efthymiou) summed by probability into the
  damage per year and the life with a design fatigue factor, each sea state's
  part said (`session.coral_longterm`).

### CORAL: any structure, part by part

- Any `coral.txt` opens in the CORAL tool as its parts (`lagoonviz.core.coral.parts`):
  a tree of its items by category and a form for each from a catalog of CORAL's
  52 keywords (`keywords.py`, with REEF3D's description of each in
  `keyword_help.py`, made by `tools/coral_keyword_help.py` from
  `coral_input.h`): name, variant, the words at fixed places, every option
  (references as lists of the model's names), the words the catalog does not
  know, the line as text. Add, duplicate, remove, move; renaming changes every
  reference. Only the changed items are written anew (`statements.py`):
  comments, continuations and the rest stay as they were.
- The items' problems are checked (undefined bodies, sections, line types, ...;
  required options; numbers) and marked in the tree; the item chosen lights up
  in the 3D view (each part drawn on its own); *Check with CORAL* runs any model.
- *Edit as parts* turns a template's model into parts (one way); *New › Any
  structure, part by part* starts from an example. Z 40 1 follows the coupling
  lines of the model.
- CORAL reads the parts after each change (`CORAL coral.txt check`, REEF3D patch
  0175; `session.read_coral()`, `run.read_parts`) and the part it does not take
  is marked with its message; names that CORAL would take for a key of the line
  are refused and said.
- The options of `hydro`, `pto` and `rotor` in groups of their own (panel solver,
  drift, excitation from the fluid; hydraulics, generator, control; drivetrain,
  aerodynamics, pitch bearings) that open and close.
- The meshes of coral.txt drawn (`meshes.py`): STL shapes, the panel meshes of
  databases and of the resistance and seakeeping studies (files or CORAL's
  analytic shapes), the meshes of `fk` and `hull_slam`.

### The fatigue of a jacket's joints from one CORAL run

- The jacket has member sensors at both ends of every brace (CORAL's
  `member_sensor`, REEF3D patch 0171) and a *Fatigue of the joints* group: the
  S-N curve, the chord and brace sides' SCFs, the time from which to count.
- *Fatigue from a run* (`session.coral_fatigue()`,
  `lagoonviz.core.coral.fatigue`): the hot-spot stresses at eight points around
  every brace-chord intersection, rainflow counting, Miner's damage on
  DNVGL-RP-C203's T and D curves, damage per year and equivalent stress ranges.
- The joints' SCFs from Efthymiou's equations (DNV-RP-C203 2005, App. B; T/Y,
  X and K gap joints, `lagoonviz.core.coral.efthymiou`) for each joint's
  geometry, its brace's axial force classified K / X / Y at every time of the
  run (Figure B-1); or given, the same for every joint. The hot-spot points
  follow the RP's eq. 3.3.1.
- The jacket is now built from frame members by default. A superelement gives
  the same joints' damage with CORAL's static correction (REEF3D patch 0173,
  10 modes); without it, 0.5 - 1.1 of the full frame's.

### The CORAL tool: floating turbines, jackets, wave energy converters, moored boats

- *New* in the CORAL tool makes, besides the turbine on a monopile, a floating
  wind turbine (platform from a hydrodynamic database: WAMIT, CORAL's or its
  panel solver; mooring lines; tower, RNA, rotor), a turbine on a jacket (legs,
  bays, X braces, transition piece; frame or superelement), a point absorber
  (float, panel solver or database, heave or free, PTO tuned or given, tether) and
  boats moored in their berths (hull types, boats, ropes to piles and floating
  cleats). Each kind has its form; the files they name are copied into the
  case's `coral_files`.
- **Import**: OpenFAST without SubDyn makes a floating turbine (ElastoDyn's
  platform, HydroDyn's WAMIT files and drag, MoorDyn's lines); `berths.csv` the
  boats of a marina.
- Checked with CORAL: the IEA 15 MW on the VolturnUS-S from its OpenFAST files has
  CORAL's validation 37 periods (surge 128.9 s, heave 19.85 s, pitch 28.43 s, yaw
  83.4 s) and, operating, thrust 1.466 / 1.697 / 1.020 MN and platform pitch
  2.77 / 3.48 / 1.70° at 8 / 12 / 18 m/s (validation 37: 1.399 / 1.699 / 1.021 MN,
  2.57 / 3.50 / 1.70°); the jacket example has validation 04's first mode
  (0.357 Hz).

### The CORAL tool: an idling or operating rotor

- An OpenFAST import brings the RNA as its parts (nacelle and yaw bearing, hub,
  blades) and the rotor: AeroDyn's blade and polars, the tower's diameters,
  ServoDyn's DISCON (rated power and speed, efficiency, K, ROSCO's pitch gains).
  *Rotor* in the tool: parked (one body), idling (feathered) or operating (the
  controller) in a steady, sheared wind. The files go into the case's
  `coral_files` with coral.txt.
- The IEA 22 MW operating in CORAL from the builder: 22.0 MW at 7.05 - 7.08 rpm from
  11 to 24 m/s, thrust 1.68 MN at 16 m/s (OpenFAST 1.70), 8.3 MW at 8 m/s
  (OpenFAST 9.4; K below DISCON's for CORAL's torque law).

### A wind turbine for REEF3D::CORAL: the CORAL tool of the set-up

- *Modules › CORAL structure (coral.txt)* in the Guided tab makes CORAL's model of
  a wind turbine on a monopile from its description: the pile and the tower by
  stations, the foundation (clamped, linear, sand, clay), the transition piece, the
  RNA as one rigid body, the wave loads (Morison, Rainey, Kristiansen-Faltinsen,
  slamming), the damping, the waves (REEF3D's with Z 40 1, or CORAL's own). Each
  change writes coral.txt at once; Z 40 1 goes into ctrl.txt.
- **Import** from OpenFAST (.fst: ElastoDyn, SubDyn) or windIO (.yaml): the IEA
  15 MW and 22 MW monopile turbines come in with their first frequency within 1 %
  of CORAL's (0.172 and 0.157 Hz).
- The masses and the first frequencies at once (a beam model,
  `lagoonviz.core.coral.estimate`); **Check with CORAL** runs the standalone CORAL
  on the model (static equilibrium, modes).
- coral.txt is drawn in the 3D view with the case set-up, the builder's as tubes,
  any other by its members and bodies.
- Scripting: `session.coral_default()`, `session.set_coral_model()`,
  `session.coral_model()`, `session.check_coral()`;
  `lagoonviz.core.coral.importers.import_turbine()`.

### Ice floes (FNPF): overwash, new ice keys in the set-up

- With overwash on (REEF3D A 414 1), the ice floes carry the field **h_over**, the
  depth of the water on each floe's top (m), in the store and the VTP files: choose
  it under *Colour by* like *speed* or *contact_force*.
- The catalogue knows the new commands of hans_dev (`tools/command_catalog.py
  --update`): ice A 413 (air-ice drag), A 414 / A 415 (overwash, weir coefficient),
  A 416 (cap of the lid pressure), A 417 (form drag of the floe edges), and A 270,
  A 759, F 49, G 61, I 16, X 326 - X 328. The Guided tree has them under *Modules >
  Ice floes* and beside their neighbours.
- The edge form drag of the floes (A 417) defaults to 0.5 in REEF3D hans_dev from
  patch 0008 on; the catalogue shows the new default.

### The set-up by task: the Guided tab

- The Set-up panel opens at **Guided**: ctrl.txt and control.txt by task, not by
  key - *Model*, *Domain and grid*, *Bed and terrain*, *Structures*, *Water and
  physics*, *Boundaries*, *Waves*, *Initial state*, *Modules*, *Output*,
  *Numerics (expert)* - each node a form of its settings in words, with their
  values, defaults, choices, and tables for gauges and solids. *Level* (Basic,
  Standard, Expert) and the case's solver (A 10) choose what shows; a module that
  is off shows its switch; *Find a setting* goes to any key by words or number.
  A line in a file is always shown; each page lists the lines it writes.
- The Map, Sea, Porous, Solids, River and Blocks tabs are tools in their nodes now
  (`SetupPanel.show_tool`); the `control.txt` and `ctrl.txt` tabs edit the files
  line by line as before.
- Where each of the 1476 keys goes: `catalog/gui_schema.json`
  (`lagoonviz.core.data.gui_schema`), drafted and rebuilt from a reviewed workbook
  with `tools/gui_schema.py`. The files stay what REEF3D and DIVEMesh read.

### Flow texture (LIC)

- **Flow texture of** on the free surface, the Free Surface AMR, the bed and slices:
  the flow drawn as streaks over the whole surface (line integral convolution, as
  ParaView's), so eddies, separation and rip currents show at once. Over a surface
  the horizontal flow, on a slice the flow in its plane. The streaks darken and
  lighten the item's colours (*Texture strength*), with *Streak length*, *Texture
  size* and *Flowing streaks* (moving downstream from frame to frame, so a film
  shows the way the water goes). Made beside the window (600 pixels: about a
  second), coarser while the time moves; in films, stills and Blender's path
  tracing too (`lagoonviz.core.lic`, `DataManager.lic_texture`).

### The results: hardened, clearer

Every item kind was added to runs of NHFLOW, CFD (with and without mesh
refinement), FNPF and NHFLOW AMR, every control of its Properties used as a person
might (at its least and most, text that is no number), the item read and drawn
after each change as the 3D view does; the timeline's controls and every menu
action too. What broke is fixed; a test does the same from now on.

- **Streamlines of** offered the arrows' choices (`velocity (white)`, ...), which
  are no fields: chosen, every frame failed. It lists the vector fields.
- **Another dataset** (or case) for an item fitted what it is coloured, cut and
  drawn by to the new output: an iso-surface of `phi` moved to a CFD run's bed
  failed at every frame ("no variable 'phi'"). Its variable, iso-surface, contour
  lines, arrows and streamlines are now the new output's where it lacks them (one
  undo step).
- Streamlines on the free surface with a volume chosen (the list's only kind) used
  the volume as the surface; they use its run's free surface.
- A Free Surface AMR item shown without its patches, of an output with no levels,
  failed at every frame.
- A statistics map is written beside and put in place: read meanwhile it was half
  a file; a broken one is no map, not an error.
- A choice list emptied set its property to nothing.
- *Add* in the menu: what cannot be added (a river corridor with no domain) is
  said in the status bar, not raised.
- The Set-up panel with a case whose folder is gone no longer raises.
- **Properties say why an item is not shown** (a frame that cannot be read or
  drawn), at the top in red, until it is shown again; before, only the status bar
  said it for a moment.

### The set-up: hardened, clearer, quicker

Every button, box and field of every Set-up tab was used as a person might (at
its least and most, with text that is no number), in a case, without one and with
odd input files; what broke is fixed, and a test does the same from now on.

- **Blocks: Start did nothing** but raise an error: the tide's start time had taken
  the name of the method the button calls.
- **Blocks: Attach river made cells 1 mm long** unless a length was typed (the
  field started at its least, not at *twice across*): over a million cells, all
  the memory. Every length field of the tab starts where it should.
- **Grids too large are refused, with what to change**, not made: a river corridor
  of more than 20 000 cells along, 2 000 across or 5 million in all, a block edge
  of more than 20 000 cells, a block of more than 5 million cells, 20 million in
  all. Typed in, they held the window for minutes or asked for 149 GiB; the
  fields' ranges follow. The controls show the grid in force again.
- Blocks: the nodes put onto the edges' lines are found with a tree, not against
  every point of the line (an edge of 20 000 cells needed 24 GiB for it); a
  river corridor's cross-sections are found on a line of points no closer than a
  fortieth of its width (20 000 cells along: 20 s, now 1 s).
- River, Blocks and Map: an error of a click is said in the panel (not only
  printed), with a wait cursor while it works; the tab shows the case's values
  again.
- **Input files**: a value the program could not read (no number, `nan`, `inf`, a
  decimal comma, a decimal where a whole number is asked) is not written; the
  field is framed in red with why. The selected line's problems are in its form,
  the list counts them, *Next problem* goes to the next; text that is no command
  is listed (*Not a command*) and can be removed. *Delete* removes a line, *Return*
  goes to its values. Text typed in *Text* is kept until applied, and applied when
  leaving it.
- Porous and Solids: `nan` and `inf` are no numbers.
- **Save** into a folder that cannot be written says so; closing with edits that
  could not be saved closes nothing.
- **Stop DIVEMesh**: the run button stops a DIVEMesh that runs; DIVEMesh's output
  that cannot be read is said.
- **Input check**: a finding in a line of an input file is a link to that line.

### A film path traced is not lost at its very end

- Hans: a film rendered every frame with Blender, then stopped with an error.
  Blender ending with an error after every frame is rendered (and stamped with
  its key) - failing as it quits - no longer fails the film: the frames are
  made into it, the log says how Blender ended. Before the last frame it is an
  error, as before.
- When ffmpeg cannot make the frames into the film, the error says what ffmpeg
  said and where the frames are (it said only that a command failed).

### A crash leaves its trace; white water never stops a film

- LAGOON's log goes to a file by default (macOS: `~/Library/Logs/LAGOON/lagoon.log`;
  `LAGOON_LOG` names another), the run before kept as `lagoon-previous.log`: a
  crash of LAGOON started from the Dock left no trace (its stderr goes nowhere).
- A film or still path traced goes on without white water when making it fails
  (the export says why), not stopped by it.
- CFD's free surface coloured by nothing is read with its velocity: the view and
  the white water share one cut of the volume, not a second one at every frame.

### White water: none on CFD's waves before they break

- A CFD flume rendered with Cycles (white water Heavy) had much foam where the
  waves were made and on their way to the beach, before they broke. CFD's free
  surface, cut from the volume and put on a grid, is rough from cell to cell
  (the highest point of each cell, the velocity under it); its curvature and the
  flow's convergence, derivatives that make the roughness larger, found sharp
  crests and trapped air on every wave. They are now taken of it smoothed over
  a cell or two, and air is trapped only near a breaking crest (within half the
  water depth), for every solver: the flow converges in front of every crest,
  only a breaking one draws air under. A train of steep waves that do not break
  has next to no white water; a breaking crest as much as before.

### CFD in Cycles: water when its body cannot be made, and why

- The coastal pier in Diorama (and Diorama classic) was a flat, matte, opaque
  sheet with no reflections: CFD's body of water (the volume where phi >= 0)
  could not be made, and its free surface then went to Cycles as a plain
  surface. It is now drawn as a free surface's water (glass down to the bed,
  as FNPF's), after any error there, and the export says why the body was not
  made ("...: its body of water not made (...)").

### CFD in Cycles: white water on water coloured by nothing, coloured water glossy

- A CFD film showed no white water although the waves broke. Its free surface
  coloured by nothing (drawn as water, as a film wants it) was read without its
  velocity, and the white water turned itself off without a word. Its velocity
  is now read for the white water whatever it is coloured by; the water shown as
  an iso-volume of phi (from 0) gives it too (its top); and when there is none,
  the export says why ("no white water: ...").
- CFD's free surface coloured by a variable (its velocity, as a case opens) or
  see-through was a plain matte surface in Cycles; it is water now, glossy and
  smooth, as a free surface coloured by a variable is.

### White water on CFD's free surface

- A CFD run rendered with Cycles showed hardly any foam. Its free surface, cut
  from a volume of fine cells, was put on a grid of those cells (5 cm in a river
  80 m long): the particles, a fraction of a grid cell, were millimetres across,
  too small to see, and so many that the limit of 400 000 dropped the oldest,
  the foam. A free surface is now put on a grid of at most 400 points along its
  longer side (`FoamSettings.grid`), and at the limit only as many particles are
  born as have gone, so the foam stays. Coarser, the warm-up before a still is
  also quicker (a river: 70 s of white water work became 1.5 s).

### NHFLOW's membranes, with the collar of a flexible bag

- LAGOON did not show NHFLOW's membranes (X 330). It now reads them, from
  `REEF3D_NHFLOW_Membrane_VTP` (one file per membrane and output, at the
  membranes' own print interval: the time from the files or their `.pvd`) or
  the store (`particles/nhflow_membrane`, P 18), as the item *Membranes*: the
  fabric, coloured by its node and triangle values (`dp`, `tension`, `load`,
  `displacement`, ...). `lagoon-convert` stores them.
- The collar of a flexible bag (membrane.dat `collar D m EA EI`), a floating
  pipe ring, has its centre line on the bag's top edge, but REEF3D writes no
  pipe. LAGOON draws it as a tube of diameter D through the nodes that started
  on the top edge (at or above `attach z`, else z_top), from membrane.dat in the
  case folder; the tube carries the values of its nodes.

### NHFLOW's direct forcing solids in the store (SPEC 12)

- A store copied elsewhere showed DIVEMesh's solids but not NHFLOW's direct
  forcing solids (A 581 - A 590): those came only from ctrl.txt or
  REEF3D_NHFLOW_FORCING_VTP next to it. They are now the store's group
  `forcing` (role "forcing", the arrays of `solids`); REEF3D writes it with
  P 18, `lagoon-convert` from the case. LAGOON shows it where the case folder
  has no ctrl.txt (`Store.forcing_solids`, `StoreWriter.set_forcing_solids`).

### Reload: an item whose dataset is gone shows the case's current one

- A Structures item kept DIVEMesh's solids of an earlier run (S 10) after the
  case was changed to NHFLOW's direct forcing solids (A 581) and run again:
  that dataset no longer exists and the item drew nothing. On Reload, an item
  whose dataset the case no longer has now shows one of the case's main datasets
  of its kind that no other item shows, else its kind's default; the console
  says which.

### Slices in the water, or within an iso-volume

- Kelley: a slice of a CFD case showed the air too, though an iso-volume showed
  the water. A slice has *Within*: an iso-volume of its case, the slice shown only
  where that one's variable lies in its range (a calculated field's too),
  following its range as it changes. A new slice is within the case's iso-volume
  when one is shown, else a CFD run's slice starts with *Water only* (phi >= 0).

### CFD with mesh refinement and solids: the coastal pier as it is

- Fixed: with *Without solids* everything under one of DIVEMesh's solids was taken
  as in it: the free surface under the pier's deck was cut away. DIVEMesh's
  REEF3D_Solid.vtp has every flat face turned up (a box's bottom as its top), and
  the test counted the faces above a point by their facing. A solid whose faces are
  not oriented (each edge not run once each way) now counts by the number of its
  faces a ray crosses, odd inside; oriented ones (STL, bodies) by the winding as
  before, so overlapping solids stay inside.
- Fixed: with *Without solids* a solid reaching a side of the domain was cut from
  the volume's outside at one side and stood there at the other (the coastal
  pier's beach, from wall to wall: cut at y = 0, still there at y = 2.4). The ray
  up that tells a point in a solid started a little aside, to one side only; on a
  solid's side face it lay outside at the high x or y. It is tried to the other
  side as well now, where a solid's side stands in plan.
- Fixed: where the mesh was refined, the volume's outside looked sunk in. The
  faces of a refined block and of the coarser cells round it do not match (a
  coarse face against four fine ones), so they stayed in the outer surface: the
  walls of every block and of the hole round it, inside the volume, their shading
  carried round the edge where a block reaches the domain's side. A see-through
  or cut volume and CFD's water when path traced (its iso-volume) had the boxes
  inside. The outer surface is the domain's sides alone now (on the pier, 984 000
  triangles became 384 000).
- Fixed: in the Diorama and Open ocean the water's sides on the stand hung from
  every open edge of CFD's free surface: its seams (each piece of the volume and
  each refined block cut on its own, with points of their own), the holes round
  the piles and the gap the deck was cut from. Walls of water stood across the
  flume at every seam and a glass box under the pier. Only the outside edges have
  sides now: on the domain's sides, or with no water beyond them.
- *Without solids* on CFD's free surface also leaves out the sheets that lie on a
  solid's top and are not joined to the rest of the water: REEF3D keeps the level
  set in a solid's cells (the deck holds the water of an earlier wave), so the
  free surface lay as a film in the deck or a cell over it, water on the deck
  where none was. A piece of the surface all of whose points have a solid within
  the interface band (F 45 cells of the smallest cells) below goes; a wave going
  over the deck is joined to the sea and stays, as does a body of water thicker
  than the band.

### Calculated fields

- A case's *Calculated fields* make new variables of REEF3D's, as ParaView's
  calculator: `nu_rel = eddyv / nu` (the eddy viscosity over the water's, Kelley's
  relative viscosity), `speed = mag(velocity)`, one per line or separated by `;`.
  They are variables of every output that has what they are made of: to colour
  by, for contour lines and a slice's iso-line, and as iso-surfaces and
  iso-volumes (the fluid where `nu_rel` is above 100). Expressions take the
  variables by name, `velocity.x`, arithmetic, comparisons, `and or not`,
  `sqrt abs exp log log10 sin cos tan arctan2 mag min max where clip` and the
  case's constants `nu rho nu_air rho_air g pi` (ctrl.txt's W 1 - W 4, W 22);
  nothing else runs.

### The app icon rounded while LAGOON runs (macOS)

- Fixed: on macOS the Dock showed LAGOON's icon as a square while it ran (Qt puts
  the window icon there as it is), though the app bundle's icon is the rounded
  macOS shape. LAGOON now shows the same rounded icon while it runs
  (`resources/icon_macos.png`, made by `packaging/macos/make_icon.py --running`
  from the same source); other systems keep the square one.

### CFD's free surface is water in the 3D view's looks

- Fixed: in Open ocean (and every cinematic look) CFD's free surface, an
  iso-surface of the level set phi at 0, was drawn as a plain matte surface in a
  light grey-teal, not as water: no sky reflected, no glint, opaque, without the
  water's sides on the stand; it looked like plastic, not like the sea. It is
  water now as a free surface is (the look's water colour, glossy, the sky
  picture reflected, a little see-through with its sides down to the bed; in the
  engineering looks the water's sheen). So are the iso-surface of VOF at 0.5
  (VOF-PLIC) and the iso-volume of the water (phi from 0).

### Volumes without the solids in them

- The volume, slices, iso-surfaces and iso-volumes have *Without solids*: cut
  away where they lie in the case's solids (DIVEMesh's, NHFLOW's direct forcing
  solids, the floating bodies at the time shown), where REEF3D writes its volume
  too but no water flows (a weir's body, piers, baffle blocks). The cut follows the
  solids' faces (each cell edge entering one cut where it does); a solid's corner
  inside a cell is cut off it. Porous structures stay.
- In a solid: a ray straight up crossing its faces, tops counted +1 and bottoms
  -1, so solids that overlap and STL geometry work alike; points on a solid's
  face count as in it (a solid up to the domain's top or bottom is cut there too).
- On the river weir (1868 faces of its body, piers and baffles, a slice of
  350 000 points) the cut takes 0.3 s.

### Porous structures, layer by layer (CFD and NHFLOW)

- A CFD case with porous structures (VRANS, ctrl.txt: B 270 boxes, B 274
  cylinders, B 281 / B 282 wedges, B 291 plates) opens with a *Porous structures*
  item, before a run and after: each structure as REEF3D fills its cells, the
  later one holding where they overlap, so a rubble mound's armour, filter and
  core lie side by side (as bands on a flume's side) and not one inside the other.
  Coloured by `d50` on greys (also `porosity`, or `layer`), half see-through over
  the flow in them, with outlines where one layer meets the next.
- Structures have an *Outlines* setting (off, dark, white): their edges, drawn
  towards the camera.
- NHFLOW too: its porous body (B 210 - B 219) with its layers below the exposed
  surface (B 202 armour and filter, B 201 the core; the faces on the domain's
  sides, between the shapes, the 2D ends and, with B 203 1, on the bed expose
  nothing), as nhflow_geometry_layer.cpp has them. A breakwater's trunk shows its
  layers on its ends (Yue's flume: armour 0.075 m, filter 0.045 m, the core);
  another body its outside. NHFLOW's own file of the body is then not shown
  besides.

### Export image with Blender Cycles: a still like the film's frame

- *File → Render still with Cycles* is gone: *File → Export image* has a
  *Renderer*, LAGOON or Blender Cycles, as *Export animation* has. With Cycles the
  samples and the white water are chosen as for a film, and every size of Export
  image is offered (also beyond the GPU's 8192 pixels, a width in cm at a print
  resolution), as PNG, JPEG or TIFF; the time and colour bars stay off, as in a
  path traced film.
- The still was path traced at 64 samples and Full HD alone, whatever the films
  were made with; it is now the scene, look, samples, white water and size of a
  path traced film's frame at that time.
- Fixed: path tracing while the time was moving (playing, or the slider held)
  read the surfaces as the window shows them meanwhile, coarser (large CFD
  volumes' iso-surfaces, large surfaces in streaming). It reads them at full
  detail now; Export image also stops playing first, as Export animation does.
- `path_trace` writes stills as `.jpg` and `.tif` too, with `dpi=`.

### CFD with VOF-PLIC: the free surface where the PLIC interface is

- A CFD run with VOF-PLIC (`F 80 4`) opens with its free surface at `phi` = 0 as
  before, but REEF3D now prints that `phi` as the signed distance to the PLIC
  planes (REEF3D patch LAGOON/0030). Before, it was the solver's phase marker
  (+1 / -1, (vof - 0.5) dz in the interface cells), whose zero lies at the cell
  centres: crests and troughs came out as flat terraces, up to 0.37 cells off. A
  PLIC run written with the marker (found from a sample of `phi`) opens with the
  iso-surface of `VOF` at 0.5 instead, when it printed `VOF` (`P 72 1`), within
  0.03 cells of the PLIC planes on resolved waves.
- The water-side colours of a PLIC run come from half a cell under the surface,
  not from below an `F 45` band, which a sharp interface does not have.
- Path tracing and white water take `VOF` at 0.5 as the water's surface, as `phi`.

### CFD's free surface: the velocity of the water under it, not twice it

- Fixed: on a spillway (a CFD run with mesh refinement) the free surface showed
  about twice the velocity of a slice through the same water (11.5 m/s on the
  chute where the water flows at 6.5 m/s, 8 m/s over the stilling basin's jump
  where it is 2 m/s). Its water-side colours were taken at `phi` = depth and
  2 depth below the coarsest grid's interface band, half a metre and a metre
  under the surface, and extrapolated up to it (2 v(depth) - v(2 depth)): in a
  layer a metre thick the deeper one lies in the slow flow at the bed or across
  the jump, and the extrapolation doubled the velocity.
- The velocity (and every variable but the pressure) is now the water's at
  `phi` = depth, not extrapolated; the pressure is still extrapolated, its
  hydrostatic part taken out.
- With mesh refinement each grid level takes its depth from its own cells (REEF3D's
  band is `F 45` cells of each grid): 0.24 m on the weir's 0.1 m cells instead
  of 0.49 m. The surface on the weir now agrees with a slice under it to a few
  per cent. Without pressure only the one layer is cut: the water-side colours
  cost half as much (0.9 s instead of 1.8 s a frame on the weir).

### CFD mesh refinement: the refined free surface with P 180 too

- Fixed: a CFD run with mesh refinement that also wrote its free surface
  (`P 180 1`) opened with that surface, which REEF3D makes from the level set on
  level 0 alone: the refined cells did not show on the free surface. It opens
  with the free surface cut from the refined volume now (*Free surface*, finer
  where the blocks are); the P 180 surface is in the scene, switched off, as
  *Free surface (level 0)*.

### CFD with mesh refinement: frames in a fraction of the time

- A refinement that stays where it is (CFD's G 15 box round a structure) is
  planned once: the outer surface of the volume with its blocks found its outer
  faces again for every frame, and a slice cut every piece anew (the blocks'
  files are each output's own, and the plans went by the files). With 64 blocks
  in a volume of 1.1 million points the outer surface takes 0.4 s a frame
  instead of 2.0 s, a slice 0.15 s instead of 0.55 s.
- Many blocks: the time grew with the square of their number (every block asked
  every other whether it is a neighbour, for every array, frame and item). With
  1000 blocks the free surface takes 2.3 s a frame instead of 8 to 10 s, the
  outer surface 1.3 s instead of 12 s, a slice 0.4 s instead of 8 s.
- The blocks an iso-surface passes through are cut as one piece (a thousand
  blocks were a thousand cuts, three times with the water-side colours), and
  those it does not pass through are not made. The surface has the same points
  and values; its triangles come in another order.
- A block's values at its nodes are worked out once per frame and array,
  whichever items show them (the free surface, a slice and the volume each made
  all of their own), and the volume's cells under the blocks are found from the
  cells near them only.
- Blocks that move with the flow are cut anew as before (the outer surface 1.4 s
  instead of 2.1 s, a slice 0.65 s instead of 1.25 s with 64 blocks).

### Slices: the water alone, the line of an iso-surface

- *Water only* (slices of a CFD run): the slice only where the level set phi is 0
  or more, cut at the free surface; its grid lines end there too.
- *Iso-line of*, *Iso-line value* and *Iso-line colour* (every slice, under the
  contour line settings): the line where an iso-surface of a variable crosses the
  slice (phi at 0: the free surface on it), 2.5 px wide in white, black, red or
  yellow (at first it was drawn as a thin dark contour line, hard to see on a
  coloured slice).
- A slice's contour lines lie on it and are drawn towards the camera, as its grid
  lines (they were lifted in z, up the plane of a vertical slice).

### The first frame of a case is shown sooner

- Opening a case reads only the frame shown (the others when the time gets to
  them), but the first frame did more than that before it was shown. A LAGOON
  store's surface read the first and the last output of every variable whole to
  see whether it stays the same (a still water depth): a variable that changes
  is now told from a few tiles of both. And the samples over the run (for arrows
  and contour lines) are taken in a thread of their own after the frame; for VTK
  output they were five more outputs read first. The first free surface of a
  store of 1.5 million points shows in 0.30 s instead of 0.65 s, of a store with
  3000 outputs in 0.12 s instead of 0.45 s, of a VTK case in 0.6 s instead of
  1.4 s (bed and free surface).

### CFD from a LAGOON store: the free surface cut faster, horizontal slices at once

- The iso-surface of a volume (CFD's free surface, the level set at 0) is cut in
  two thirds of the time, the same surface point for point: in a 5.4 million
  point volume with water-side colours 1.35 s a frame instead of 2.0 s, without
  them 0.45 s instead of 0.55 s (two cores). The cut points on the same edge are
  found by one plain sort, the triangles are turned to face the rising field
  with a third of the work, and the tetrahedra are sorted by their case once.
- The cells of the levels the surface passes through are kept once per block. A
  list was kept for every depth that band ever had and never dropped: after
  8 frames of that volume 565 MB, now 99 MB, and it no longer grows while
  playing.
- A horizontal slice of a CFD volume in a store reads only the two levels round
  its plane (the whole volume was read and all its cells searched for every
  frame): 0.05 s instead of 1.9 s a frame, 73 000 points on the grid instead of
  1.7 million, with the same values and grid lines.

### A case opens without an output that does not read

- An output folder or store whose first file is empty or cut short (a run just
  writing it, a full disk) no longer keeps the whole case from opening: the
  case's other outputs are shown, and the Python console and the log say which
  one is not and why. Opened by itself, such an output says why as before.

### VTK output: frames read in half the time, long runs open faster

- The normals of a frame read from VTK files (.pvtp, .pvtu) were most of the time
  it took to read: for triangles that stay from output to output (a VTK surface,
  a volume's outer surface, a vertical slice) they are now added up with a matrix
  kept for those triangles (not with memory use *Low memory* or *Streaming*), and
  for triangles that change (an iso-surface) their three components side by side.
  A free surface of 720 000 points reads in 0.09 s instead of 0.22 s, the outer
  surface of a volume of 8.6 million points in 0.24 s instead of 0.56 s (two
  cores); the normals are the same to single precision.
- The first frame of a volume finds the outer faces of its MPI pieces side by side
  (8.6 million points: 4.2 s instead of 6.2 s on two cores).
- A case folder of a long run on many processes opens faster: its output folders
  are listed by name (150 000 files: 0.6 s instead of 1.3 s), also each time a run
  being followed writes a new output.
- A VTK file with its arrays inline (written by ParaView and other tools, not by
  REEF3D) opens at once: a file of 67 MB took 24 s, and the time grew with the
  square of its size.

### Wave analysis: small fixes

- The lag between a computed and a measured series is found also when it is less
  than half a time step (it read as 0 s).
- The reflection analysis and the transfer function (RAO) count the highest
  frequency of a segment with an odd number of values fully, as the spectrum does.

### Large CFD volumes: a coarser free surface while playing

- While the time moves, the iso-surface of a LAGOON store's volume of more than
  1.5 million points is cut from every 2nd (3rd, ...) grid line across, all levels
  of its band, in every memory mode (before: only surfaces, in streaming): in a
  5.4 million point volume with water-side colours 0.42 s a frame instead of
  1.23 s, the surface within a cell of the whole one. As soon as the time stands
  still the frame is shown at full detail; films and stills are always full.

### Large CFD volumes: the free surface searched near itself

- An iso-surface from a LAGOON store (CFD's free surface) reads the level set only
  around where the surface was in the frame before, and more where it reaches the
  edge (**Searched**: *near the surface*, the default; *whole volume* as before,
  for drops and bubbles away from the surface). The surface is the same as from the
  whole volume. In a 5.4 million point volume a frame took 0.35 s instead of
  0.47 s; with the water-side colours the cutting dominates (1.2 s).
- The water-side colours look up their nearest points on all cores.

### Mooring lines of every type

- REEF3D writes the mooring lines of every type (catenary, quasi-static bars,
  dynamic lines, springs) into the LAGOON store with P 18 (particle set
  `cfd_mooring`, `nhflow_mooring`, `fnpf_mooring`, role `mooring`; REEF3D patch
  LAGOON/0028), and dynamic lines as REEF3D-Mooring .vtk files like the others
  (before only as REEF3D_CFD_Beam files, which LAGOON does not read). LAGOON shows
  them as *Mooring lines*, coloured by Tension (SPEC 10).

### An object without its shadow

- Bodies, structures, DEM elements, ice floes and rod trees have a **Shadow**
  setting (on by default). Off, the object casts no shadow in the sun's looks and
  in path tracing (Blender: not seen by shadow rays); it is still lit itself.

### Offshore structure: a material in offshore yellow

- Bodies, structures and the other objects have a new **Material**, *Offshore
  structure*: painted steel in offshore yellow (#f2b300, as RAL 1003 signal
  yellow), glossy in the cinematic looks and in path tracing (a clear coat, not a
  metal's reflection).

### Nets

- The nets of bars REEF3D computes (X 320: quasi-static and dynamic bag,
  cylinder, cone and wall nets) are shown with their run, as *Nets* coloured by
  their tension: from the REEF3D-Net .vtk files of `REEF3D_<SOLVER>_6DOF_Net`
  (legacy unstructured grids of line cells, now read), or from the LAGOON store,
  where REEF3D writes them with P 18 (particle set `cfd_net`, `nhflow_net`, role
  `net`: the knots with Tension, Velocity and Acceleration, the bars with the
  number of their net; REEF3D patch LAGOON/0027). `lagoon-convert` puts the .vtk
  files into the store (`--outputs net`).

### A slice's grid lines on the slice

- Fixed: a slice's grid lines floated clear of it, a grid on each side (in a
  flume a few centimetres off the slice, two grids side by side, the lower edge's
  lines over the bed). They were lifted off the slice by a share of its length. They
  now lie on the slice and the 3D view draws them a thousandth of their distance
  towards the camera: in front of the slice, exactly where they belong on the
  screen, from either side and at any zoom.

### CFD's free surface: read near the surface, cut on all cores

- From a LAGOON store, CFD's free surface reads the level set and then the other
  arrays only for the levels it passes through (and down to where the water-side
  colours are taken), instead of the whole volume of every frame; the water-side
  colours are cut from those levels, not from the volume read a second time. With
  mesh refinement, the seams of the blocks read the volume only round the blocks.
  The surface is the same; in the AMR wave flume of 0.76 million points a frame took
  0.5 s instead of 1.1 s (with the water-side colours: 0.9 s instead of 1.1 s).
- Iso-surfaces of large volumes (200 000 points per frame and more) are cut in
  processes of their own, one per reading thread (at most the cores but one), so
  frames read ahead are cut side by side: in threads Python cut one at a time.
  Not in the low memory and streaming modes; `LAGOON_CUT_PROCESSES=0` turns it
  off. `python -m lagoonviz` no longer starts a second window in such a process.

### The timeline alone below the 3D view

- LAGOON starts with only the timeline below the 3D view: the Plots, Free surface
  lines, Run monitor and Python console panels are in their places but hidden.
  *View* shows them, and ticking time series or free surface lines brings up their
  panel. *Reset layout* goes back to this. The layout saved before is reset once
  (layout version 6).

### Playing and the slider after 0092

- CFD's free surface still played jumpily: frames read on several threads come in
  batches, and over a few seconds without a new one the pacer took it for "nothing
  comes" and raced through the next batch. It now measures over the last twelve
  frames that became ready (the rate holds between batches) and paces whenever
  frames are being read, not only while few are ready; it counts up to 48 frames
  ahead (a count stopped at six grew as playing moved on, and paced itself).

- Fixed: with 0092 a case played at one frame in 2 s, or seemed not to play: once
  every frame was read (or near the end of the range) the pacer took "no new frames
  ready" for "frames come slowly". It now paces only while frames are being read
  and fewer than six (or than are left) are ready.
- Fixed: the timeline stuck at the first frame (play, the slider): reading ahead
  queued the whole play range at once (performance memory use), and the frame
  asked for waited behind all of them (frames cut from a volume: minutes). A few
  frames are queued at a time now, and stopping or taking the slider drops those
  not started.
- The frame budget counts each frame's triangles: a store's surface makes its own
  for every frame, and a free surface of a million points held twice the budget;
  reading a whole play range ahead could run the computer out of memory.

### CFD's free surface coloured from the water

- With CFD mesh refinement the free surface showed a step in pressure (about
  40 Pa in a wave flume with 25 mm and 12.5 mm cells) and in velocity at every
  block edge. The water is the same on both sides (6 cm under the surface the
  blocks and the volume agree to 0.3 Pa); the step was where the colours were
  taken: at `phi` = 0, inside the level set's interface band, where the density
  is smoothed over `F 45` cells and the pressure carries part of the band's
  hydrostatic pressure, about 0.15 x the band x rho g, so half as much on a block
  of half the cells. The free surface's colours now come from the water under the
  band of the coarsest grid (`phi` = depth and 2 depth, extrapolated up to the
  surface): the step falls to 0.3 Pa (spread 3 Pa) in pressure and to a quarter
  in velocity, and the surface pressure is atmospheric, not 90 Pa above it. The
  iso-surface's *Colours from*: *water side* (the default for `phi`) or *surface*
  (at `phi` = 0, as before).

### CFD's free surface plays steadily, and faster

- Playing a CFD run (its free surface the level set phi at 0, cut from the volume
  for every frame) showed a few frames and then stood still for a long while: the
  frames read ahead on several threads came in batches, and playing raced through
  each batch at the frame rate. While few frames are ready ahead, it now plays no
  faster than they come (`lagoonviz.core.playback.Pacer`): steadily.
- Each frame is cut in about 40 % of the time (the Chen half-cylinder case with
  its refined block: 1.07 s to 0.40 s): the volume's cells without those under the
  blocks are kept by where the blocks are, not by output (a refinement that stays
  has the same cells in every output); where the nodes lie on the lattice is found
  once per run; marching tetrahedra gathers each cell set's corners once.

### Faster with a long run going on

- Opening a case while its run goes on (a log of megabytes that grows each step)
  took 21 s for the home folder's FNPF run: the run log was read anew a dozen
  times, since it had grown each time, and its 12000 frame paths resolved each
  time. The log is now read on from where it was (lagoon-format `read_case`),
  the paths are not resolved one by one, and a store's thousands of outputs make
  their block paths only when asked for: 1.6 s.
- A frame of a σ-grid volume from the store, as the timeline is dragged: its four
  sides are read at once, and whether a block has an array is looked up once, not
  for every output: about 95 ms instead of 300 ms for the same flume (12 blocks).

### Mirror in y

- *Mirror in y* on the case: a run of half a symmetric domain shown whole, every
  item with its mirror image about the domain's lower or upper side in y (from
  control.txt's B 10, else the results' box). `v` and the y components of vectors
  change sign in the image, vorticity's x and z components; probes, contour lines,
  arrows, the volume's outline and white water follow.
- No gap at the plane: a surface whose points stop short of it (the cells'
  centres, half a cell from the wall) is joined to its image by a strip of
  triangles; and the plane is control.txt's B 10 only when the results lie in that
  domain (a store opened in a folder with another case's control.txt was mirrored
  about that domain's side, far from its own), else the results' own side.

### Shortcuts

- *Open case* is ⌘O (Ctrl+O), *Open session* ⇧⌘O (Ctrl+Shift+O): the other way
  round before.

### Colour map

- The volume, slices, iso-surfaces (CFD's free surface too), iso-volumes and
  streamlines start with the `reef3d` colour map, as the free surface does; before
  `ocean`.

### Shadows without diagonal bands

- Structures, slices and the volume's sides were shaded in diagonal bands: the sun's
  shadow map was spread over the scene's bounding sphere (a long flume left its
  texels many times too coarse) with a bias too small for faces the sun grazes.
  The map now covers the scene's box as the sun sees it, its bias is 8 of its
  texels, slices, the volume and iso-volumes cast no shadow (views into the water:
  they only shaded themselves and the bed under the water), and no 2D view has
  shadows (from the front or the side they were only bands).

### White water for CFD

- Path traced CFD runs (Cycles) had no white water: their free surface is an
  iso-surface of the volume (phi at 0), not a free surface item, and its points are
  on no grid. It is now put on a grid of its cell size (the highest point near
  each grid point; points across the triangles too, so AMR's coarse cells leave no
  holes), the same for every output, with the water depth from the bed: spray,
  foam and bubbles where the water plunges over a weir and in the jump below it.
  The *Free Surface AMR* gets white water the same way.
- No white water is born in the last two cells along the domain's edges (one-sided
  slopes; CFD's surface bends up at an outlet).
- The warm-up before a still reads at most 24 outputs.

### FNPF and NHFLOW runs without a free surface

- A run that writes its volume (`P 10`) and bed but no free surface (no `P 180`)
  opened with its bed alone, its volume switched off: the tank was not to be seen.
  It now opens with the top of its σ-grid volume from the LAGOON store as its free
  surface (`eta`, `elevation`, `depth` and the volume's variables), and a flume (one
  cell across, or far narrower than long, e.g. 8640 m × 1.5 m) with its volume and
  bed, since from above a flume is a thin line.
- Solids a store took from a `REEF3D_Solid.vtp` another case left in the folder are
  not shown when the case's control.txt, unchanged since the run, has no solid
  commands (REEF3D patch LAGOON/0026 leaves them out of the store).

### Run monitor

- A warning when a run ends before its first output after t = 0 (e.g. N 45 100
  with P 30 1800): only the initial state is written, so there is nothing more to
  show. The end comes from the run's end record, else from N 41 and N 45 at the
  usual time step (FNPF has no main log: that of the case's earlier runs). Outputs
  with print windows (P 35, P 184, P 185) are not checked.

### Blocks for coasts and estuaries

- Edges spaced by the cells at their ends (*Spacing*: 60 m at a mouth to 1.5 km
  offshore; or growing from both ends up to a largest cell): the cells follow from
  the length, across the blocks, each edge turned its way. *Cells from spacing*
  after corners were moved.
- Circular arcs (an edge's curve): the open sea's side of a block.
- *Follow the water* (with geo.dat): an edge laid on land a margin from the water
  below F 60, bending no tighter than a radius; dragging its corner slides it along
  the shore. `lagoonviz.core.waterline` in scripts.
- *Import blocks.dat*: a grid made elsewhere as the case's blocks (its faces'
  nodes kept, the interfaces and boundaries found), to go on with in the Blocks tab.
- Open faces of block 0 (C 11 2 kept). *Pick edge* in the 2D view.
- *Attach river*: a river block on a part of an edge, along the river drawn on the
  map, its banks bending onto the cut, the discharge in at its upstream face.
- *Pieces*: a block written as several blocks for the processes (cut along i or j,
  G 54 naming the pieces); *Balance* cuts the blocks for M 10's processes, and the
  tab says how evenly REEF3D would share the cells out.
- **The tide at the open sea**: a *Tide* face of block 0 is a Riemann edge (B 520,
  B 521, B 523 written at *Make grid*) on background 1, which the *Tide* box writes
  from tidal constituents (nodal corrections and astronomical arguments), a tide
  gauge (observed or predicted) or a file of levels: `background-1.dat` and B 510,
  or the constituents as B 511; B 515 for a tide travelling along the coast.
  `session.write_tide`, `lagoonviz.core.tide`.
- **CPM**: the CPM bed (`REEF3D-CFD-CPM-Bed-*.dat`, Q 58) as a *CPM bed* item:
  the ranks' columns as one surface with the bed level, the bed shear stress and
  the bed's change since the first output; particles drawn as large as they are
  (*Size* radius, *Radius scale*; a parcel carrying several by the cube root of its
  weight); parcel paths (*Trail*) with REEF3D's parcel numbers (`id`); the parcels in
  REEF3D's own store (P 18) read as LAGOON's converter writes them.
- The command catalogue is up to REEF3D's hans_dev: Q 68 - 79 and 176 more new
  commands, the undocumented ones described from the comments of their defaults
  (`tools/command_catalog.py --update`).
- The side panels (Scene, Properties, Set-up) narrow freely: below the width their
  content needs they scroll sideways instead of stopping the splitter; the Set-up
  panel's tabs get arrows when they do not fit.
- AMR surfaces without cracks: where two MPI ranks' grids meet, the nodes on the
  border average the cells of both (the same height and normal from either side),
  and a refined patch's border lies on the coarser surface next to it.
- **NHFLOW on a curvilinear grid with mesh refinement or blocks** (`G 50`, `G 50 1`):
  the Free Surface AMR from the structured grids REEF3D writes (`.vts`) or from the
  LAGOON store (`P 18`, needs REEF3D's patch for it): every grid's nodes, each place
  drawn once (the cells another grid shows, `covered`, left out: a finer patch or the
  ring of block 0), the ranks and blocks joined without a crack. The format: AMR
  sets of curvilinear grids (`horizontal: "curvilinear"`, SPEC 11);
  `lagoon-convert` keeps them so.
- The Open ocean and Diorama looks follow the timeline about four times faster: the
  open edges of the bed and the water (for the stand's sides) were found by sorting
  rows at every frame (150 ms of 200 for a surface of 25 000 points). The run monitor
  reads the run log once per change instead of every three seconds in the window's
  thread (a quarter second for a long log).
- Path tracing (Blender Cycles): a CFD run's free surface (the iso-surface of `phi`)
  coloured by nothing is rendered as its water, the closed part of the volume where
  phi >= 0 (it was a matt sheet); coloured by a variable it stays a sheet. A Blender
  built without OpenImageDenoise (some Linux packages) renders without denoising
  instead of stopping.
- Opening or reloading a CFD run with refined blocks in its store is many times
  faster (the weir case: 43 s to 2.6 s in a VM): the blocks of every output are found
  from the set's grid table, their fields read only when shown (all of every output
  were read); the run log is read once per change, not several times.
- **Solids in the store** (format: SPEC 12, group `solids`): `lagoon-convert` writes the
  case's solids (DIVEMesh's file, or built from control.txt and its STL) into the
  store once, REEF3D with `P 18` when it begins a store (REEF3D patch LAGOON/0025);
  LAGOON shows a store's solids
  first (the run's own), so a store copied to another computer shows its structures
  without control.txt, solid.stl or `DIVEMesh_Paraview`.
- DIVEMesh's STL geometry (`S 1 1`, `solid.stl`, ASCII or binary) is built from
  control.txt too, placed as DIVEMesh places it (S 4 scale, S 7 move, S 8 turn): a
  case without DIVEMesh's own solid file (`DIVEMesh_Paraview`, e.g. synced to another
  computer) showed its boxes and piers but not the ogee weir of its STL.
- CFD: the **bed** is shown (CFD writes none): the floor of its volume, or the zero
  level of its bed level set `topo` when it writes one; not stored by lagoon-convert.
- Volumes: an **Outline** (off, dark, white), the edges of the volume's box as
  ParaView's, also while the volume is switched off (as a CFD run opens: the box of
  its first output, nothing else read); with *Outside* off, the outline alone.
- Playing a CFD run is about a third faster: the free surface (the iso-surface of the
  level set phi) makes its grid lines only when they are shown.
- 2D: grid lines (and contour lines) no longer vanish under their surface after the
  view is zoomed or moved: the camera's depth range now spans the flat layers alone,
  not 100 times the view's size to both sides (kilometres for a large model, too
  coarse for lines 5 cm over the surface).
- NHFLOW on a curvilinear grid with blocks (`G 50 1`): **Hide dry land** works on the
  Free Surface AMR (dry where the elevation is above the bed by REEF3D's film only,
  5 mm or less; also from `WL` or `wet`, which NHFLOW's AMR output wrote only with
  G 30), and the **bed** is that of all blocks and patches, from the AMR grids'
  `bed` (the bed output holds block 0 alone).
- Turn the view gradually: a slider and a degree box next to *Probe* turn it about
  the vertical through the middle of the view (0° from the top: the model's y up),
  in 2D and 3D, the tilt and the zoom kept, in steps of 1°; they follow the mouse.
- Following a run that writes into its store (P 18) no longer stalls the view: every
  few seconds only the new outputs' times are read, and the frames read so far stay.
  The case folder was read again each time (seconds on a large one) and every frame
  read anew, so moving the timeline far lagged. Nothing is looked for while the
  timeline is dragged.
- A store kept from the run before (`REEF3D_<SOLVER>-<run>.lagoon-earlier`, made when a
  new run starts) opens with its free surface and bed: opened on its own it showed
  nothing, as it was not taken for a store.
- The Free Surface AMR's **velocity**: NHFLOW's top layer (`u_top`, `v_top`) joined
  into `velocity`, as SFLOW's u, v, w: colouring by its magnitude or a component, a
  point's time series, and arrows (*Vectors of*, now on the Free Surface AMR too).
- Number boxes show as many decimals as their smallest value needs: a sphere's radius
  of 0.25 mm (0.00025) could not be typed with three.
- Frame all fits a long domain seen from the front (along x since the views were
  exchanged): in perspective its near end is larger, and with a vertical scale its
  top was cut off.
- The view from the top shows the model's axes (x to the right, y up the screen),
  also for a model turned on the map; it was north up, the model drawn turned.
  *North up* (N) turns it to north; *Top* again to the model's axes. Films and
  figures from the top follow (figures with x and y axes again).
- The colour bars under the 3D view, on films and saved images drawn as the
  printed contour legend: with contour lines of the variable a dark line at each
  level, in steps with colour bands, a point at an end where the frame goes beyond
  the range, numbered at round values (an end's number left out next to one).
- **Carve the river's channel** (River tab, with geo.dat and the corridor): where
  the terrain model sees only the water (Copernicus, most land models), the
  channel is cut into geo.dat with Manning's mean depth for a discharge over the
  water's width at each cross-section (parabolic or trapezoid, Manning's n, the
  slope from the water surface); only the water is lowered. Carving again starts
  from the geo.dat before; *Undo carving* puts it back. `session.carve_river`,
  `session.uncarve_river`, `lagoonviz.core.channel`.
- **Colour bands** (filled contours): an item's colours in steps between round
  levels of the variable it is coloured by, at its contour lines' levels, sharp in
  the 3D view, on films and when path traced; its colour bar in steps too. A
  figure's colour bar is drawn as a printed map has it: in steps with colour bands,
  numbered at round values; with contour lines of its variable, a thin line at each
  level; a point at an end where the frame goes beyond the range.
- Particles as spheres (*Draw as*: spheres): a round, lit ball at each particle
  (CPM parcels, DEM, NHFLOW's particles), coloured by its value, with shadows; as
  large as *Sphere radius* (a box and a slider) or, with *Size* radius, each its
  own radius times *Radius scale*. The vertical scale moves them, it does not
  stretch them. As fine as their number allows (162 corners each for a few
  thousand, 12 for hundreds of thousands).
- Arrows: 1000 by default (was 400).
- The volume has the free surface's options: its own *Vertical scale* (with *Sync*
  off), contour lines and arrows on its outside; slices, iso-surfaces and
  iso-volumes have their own vertical scale too. Also for a store's volume
  (NHFLOW).
- Front and side views exchanged: *Front* (++1++) now looks along the x axis, at
  the end of a flume, and *Side* (++3++) across it, the waves travelling across
  the view. The 2D view's sides follow.
- CFD's refined blocks without cracks: a block's faces take the values of the
  cells next to them (the next rank's block at its level: the mean of both; a
  coarser block or the volume: the values their cut has there), so the free
  surface has no crack along the blocks and contour lines on a slice go on across
  them. Each rank's level 0 round the blocks (in the store with the blocks) is
  left out: it is the volume's own cells, overlapping, drawn twice before.
- A case opens with its time series and free surface lines in the scene switched
  off (gauges, forces, motions): a tick shows them in the Plots panel and in 3D.
- **CERRA wind** in the Sea tab (*Source*: Open-Meteo, CERRA wind): the wind with
  the ERA5 waves from the Copernicus European Regional Reanalysis (5.5 km, Europe,
  1985 to mid 2021 on Open-Meteo), ERA5's where CERRA has none.
  `OpenMeteo.waves(..., wind="cerra")`.
- **A river over time**: a block's discharge in at its -i face from GloFAS or a
  file (`discharge-<b>.dat`, G 54 b 3), or its water level at its +i face from a
  file (`waterlevel-<b>.dat`, G 54 b 4), in the *Over time* box;
  `session.write_block_series`. Blocks.dat's G 54 types 3 and 4 are read back on
  import. Needs REEF3D's G 54 time series.
- **Faster smoothing**: blocks are smoothed on coarser grids first, then by
  red-black over-relaxed sweeps until they settle; *Smoothing* is now the most
  sweeps. A change to one block makes only that block again. The imported Tagus
  grid settles in 1.1 s (2000 sweeps took 3.1 s and had not settled); grids made
  before come out a little different (smoother) when made again.

### Bathymetry of one's own

- Points files with a header: x, y and z by its names (EMODnet's survey files,
  `.emo`: longitude, latitude, average depth) or as chosen (*Columns*); the
  overlay dialog shows what it reads. Soundings many times the grid's cells are
  averaged per cell first.
- geo.dat reaches over a case's blocks and 5 % beyond them.

### Free Surface AMR

- The AMR surface item is now called *Free Surface AMR* (Add menu, scene, Properties),
  its datasets "<SOLVER> free surface AMR". It is still what a case opens with in
  place of the free surface when the run wrote one.

### Probe

- *Probe* in the 3D view's bar (++p++), like ParaView's point inspection: a click
  on a surface lists, in a small floating window, the item, x, y, z, the time and
  output, and every array of its dataset there (not only the one drawn; vectors as
  magnitude and components). The arrays drawn show at once, the others are read in
  the background; the values follow the time. A white cross marks the point; *Copy*
  puts the values on the clipboard; closing the window or ++escape++ ends it.
  The window floats over LAGOON (moved and resized at will), so the 3D view keeps
  its size and the camera its perspective. Drags still turn the view.
- It replaces the orange probe dot: a plain click no longer places one, and the
  Plots panel no longer has a *Probe* row. Use REEF3D's gauges and probes for time
  series. Picks now count among the triangles drawn (dry land and wet bed left
  out). `DataManager.probe()` gives every array now (a `Probe` with `rows()` and
  `text()`); `probe_trace()` is gone.
- `lagoon --dev-remote`: `{"probe": [item, triangle]}` turns Probe on and clicks.

### 2D plots

- A third mode, *View → 2D plots* (++ctrl+shift+d++): the figure editor fills the
  window; the panels come back as they were with *Set-up* or *Results*. The figure
  shown is kept for the next start; *New* starts another (the tables stay).
- **Tables**: data files (text columns with units in brackets, CSV with decimal
  commas, Excel), a time-series file, the free surface lines at a moment, or
  values collected over all open runs. The *Data* tab shows them, adds columns
  from expressions (`100 * P1`, `sqrt(u**2 + v**2)`, `hm0(P3)`, ...) and copies them.
- **X-y panels**: a column against another as line, points, steps, bars or filled
  area; a right y axis; logarithmic axes; fitted curves (linear to cubic,
  exponential, power, logarithmic) with equation and R².
- *Live* draws the figure again when its files or a running simulation's time
  series change; free surface lines and 3D views follow the timeline.
- `lagoonviz.core.tables` in scripts: `read_table`, `evaluate`, `fit`, `TableSpec`.

### Wave analysis

- *View → Wave analysis* over a time window: spectra of the lines ticked with Hm0,
  Tp, Tm01, Tm02 and zero-crossing H1/3, Hmax, T1/3; reflection from two or three
  gauges (Mansard and Funke, Goda and Suzuki): incident and reflected spectra, Kr;
  the response (RAO) of a motion to a wave gauge: gain, phase, coherence. Tables to
  the clipboard, figures as PDF, SVG, PNG; `lagoonviz.core.waves` in scripts.

### Measured data on the gauge plots

- A time series item takes a *Measured file* (text columns: time, one column per
  gauge): drawn dashed in the colour of its line (by name, in order, or as
  *Measured columns* says; *Measured time shift*), in the Plots panel and the
  figures made from it. Each line is compared with its measurement over the time
  shown: RMSE, bias, r, index of agreement d, lag.
- File properties have a *…* button to choose the file.

### Clean up a case folder

- *File → Clean up case folder*: what in the folder is not the run shown, by run
  and size (leftovers of earlier runs and earlier stores ticked, other solvers'
  runs listed); moved to `LAGOON_archive/<date>/` or deleted.

### Input check

- *Check* in the Set-up panel: both input files with the command catalog, M 10 in
  ctrl.txt and control.txt, DIVEMesh's grid files for the processes (missing, extra,
  older than control.txt, geo.dat or solid.stl), no 3D output, no end; the cells,
  per process, and the time per iteration and for N 41 from the last run in the
  folder. `session.check_input()` in scripts.
- Without A 10, ctrl.txt sets up CFD (REEF3D's default) when choosing what a case
  opens with.

### Run monitor

- A *Run monitor* tab beside the plots: state (running, finished, stopped, not
  responding), iteration and time against N 45 and N 41, time step, speed, wall
  time so far and to the end (with the clock time), outputs, largest velocity, and
  small plots of the time step and the velocity. Warnings for a time step that
  collapses, a velocity that runs away, NaN, a log gone quiet, and ctrl.txt changed
  after the run started (the changes listed). *Follow* switches File → Follow
  running simulation.

### CFD cases

- A case folder opens with the run of the solver ctrl.txt sets up (A 10): a CFD
  run (with its AMR blocks from the LAGOON store) next to older NHFLOW or FNPF
  output showed their free surface, bed and volume instead, since CFD writes no
  free surface. The other runs stay selectable as datasets.
- The floating bodies of a CFD run's store (P 18 1) are shown: the 6DOF files of the
  run before, with more outputs, took their place, and the run showed no body.
- The timeline of a CFD run with AMR from the store follows the stored times: the
  blocks are written before the volume, so for one output they had no time and
  the timeline fell back to P 30 x output (0.1 s where the run was at 0.2 s).
- The output interval (P 30) comes from the copy of ctrl.txt the shown run was
  started with (REEF3D_Case/ctrl-<run>.txt, named in the run log): ctrl.txt
  changed while the run goes on (P 30 0.05 at the start, 0.025 later) made
  LAGOON's times half of REEF3D's.
- The grid lines of CFD's free surface (and any iso-surface) are drawn on both of
  its sides: an iso-surface faces the rising field, phi rises into the water, so
  the lines were lifted under the surface and hidden from above.
- A CFD case folder opens with its free surface (the level set phi at 0, an
  iso-surface of the volume) and its floating bodies; before, it showed the volume
  only.
- CFD's adaptive mesh refinement (`REEF3D_CFD_AMR`): the refined blocks of every
  output join the volume, the coarser cells under them left out, so the free
  surface, slices, iso-surfaces and iso-volumes are as fine as the refinement;
  colour by `level` to see it. *AMR blocks* draws the blocks' outlines by level.
- Iso-surfaces, also CFD's free surface, have *Grid lines*: where the surface
  crosses the faces of the cells (with AMR, of every level).
- The refined blocks also from the LAGOON store (REEF3D writes them there with
  `P 18`, an AMR set of 3D grids, SPEC 11), and `lagoon-convert` puts the
  `REEF3D_CFD_AMR` files into it.

### NHFLOW

- *Automatic range* fits the colour range to every frame shown (as *Fit range to
  this frame*, each frame); before, it was found once over a sample of the run and
  kept. *Range min* and *Range max* show the frame's range. Switched off, the range
  holds for the same colours at every time.
- The colour range of a free surface's k, epsilon/omega and eddy viscosity works:
  *Range min* and *Range max* showed and took only three decimals (1e-6 was
  0.000), and *Fit range to this frame* (Cmd/Ctrl + F) rounded to six decimals, so
  k (1e-6) and epsilon (1e-10) got the range 0 to 0. They now keep six significant
  digits.
- *Vectors of* chooses the arrows' colour too: `velocity (white)`, `velocity
  (black)` or `velocity (grey)` (they stay so on another look). Sessions saved with
  plain `velocity` keep the look's contour colour.
- The bed has the same *Vectors of* options: NHFLOW's and SFLOW's velocity at the
  bed as arrows, in white, black or grey.
- Vector arrows are spread over the area a surface covers, not over its bounding
  box: on a river winding through a wide domain the arrows asked for land on the
  water, close enough to show how the flow turns (before, a few long ones, mostly
  along the main flow).
- NHFLOW's direct forcing solids (A 581 - A 589: boxes, cylinders, jacket members,
  spheres, wedges) are shown as a structure of the case: before a run built from
  ctrl.txt, after it from the file NHFLOW writes (`REEF3D_NHFLOW_FORCING_VTP`, with
  its STL and grid solids), unless ctrl.txt was changed since.
  Before, these 3D blocks stopped the case from opening.

### The river drawn first

- River tab: **Draw the river** on the map as a line, point by point from upstream,
  before there is a bed (kept in `river.json`, drawn in yellow); **Continue
  drawing** takes it up again: points added, put into a segment, dragged, or
  removed with a right click. **Domain and geo.dat** sets the domain around it and
  makes geo.dat there; **Create river** makes the corridor and its grid along it,
  with geo.dat following the river in the bed: its thalweg, its banks at the
  water's edge plus the margin. **Fit to the bed** does the same for a corridor
  made otherwise. In a script `session.draw_river`, `session.corridor_domain`,
  `session.create_river`, `session.fit_corridor`.
- A geo.dat made in LAGOON opens with its case before G 10 is saved: LAGOON knows it
  as the case's own (the record it keeps of how it was made: the same file, the
  same place on the map, the domain).

### Statistics over time

- *Add → Statistics*: a map of the free surface (or the bed) over a time window:
  per point the max, min, mean, time of the maximum and change of each variable,
  the significant wave height
  Hs = 4 σ(η) (wave penetration, harbour agitation), when the water first arrives,
  how long it stays, the maximum inundation, the deepest water and highest level
  (run-up). Worked out in a worker thread, kept in the case's `LAGOON_Statistics`
  folder; *Compute* makes it again for a new window. In a script
  `session.add_statistics(...)`.

### The sea anywhere, rivers and tide gauges

- The Sea tab has a *Source*: MET Norway (NORA3, NorKyst, as before; Norwegian
  waters) or **Open-Meteo** (anywhere): ERA5 waves and wind from 1940 for the storms,
  the conditions and a JONSWAP wave generation (B 85 2, B 93, B 105), and
  Météo-France's sea level with the tide and its currents from 2022 for the
  conditions and the boundary hydrographs (the depth from the case's bed).
  *Automatic* takes MET Norway in its waters. An Open-Meteo API key for commercial
  use.
- *River (GloFAS)*: a river's daily discharge (Copernicus GloFAS through Open-Meteo,
  from 1984) at the corridor's upstream end or the inflow side, hourly over the
  window, as `hydrograph.dat` (ioFlow, B 60 2) or a side's `hydrograph_Q_<n>.dat`.
- *Tide gauges*: the nearest gauges of Kartverket, NOAA CO-OPS and the IOC network;
  their observed and predicted water level and the surge over the window as a time
  series to compare a run with, or the observed level as the water level at sides
  of the domain (`hydrograph_FSF_<n>.dat`, B 422).
- In a script: `find_storms(..., source=...)`, `write_waves`, `river_discharge`,
  `find_gauges`, `gauge_levels`, `gauge_boundaries`.

### A new SFLOW run, not the one before

- A LAGOON store REEF3D started on top of an earlier run's (SFLOW before REEF3D's
  fix of 2026-10-15: no volume output, so the store was not moved aside) shows the
  latest run only: an output the run log has from an earlier run into the store,
  and not from the latest (e.g. the earlier run's AMR surface), is left out, and
  the others count as the latest run's.

### The wheel scrolls the panels

- Over a number box, a choice list or a slider in the Properties and Set-up panels
  (any scrolled panel) the mouse wheel or trackpad scrolls the panel; the field
  takes the wheel only once clicked into. Scrolling down a panel no longer changes
  a value or an option by accident. The time slider keeps the wheel.

### Items added for the data chosen

- *Add → Iso-surface*, *Iso-volume*, *Free surface*, *Bed*, *Slice* and
  *Streamlines* list *Automatic* and every output of the open cases the item can
  show (a volume; for iso items also the free surface, the bed, an AMR surface):
  the item is made of the one chosen. The toolbar buttons have the same list on
  their arrow. In a script `session.add_of(kind, dataset, case=...)`.

### AMR: grid lines and patches shown or hidden

- An AMR surface has **Grid lines** (off, dark, white): the edges of the cells of
  every level, beside the patch outlines in their own colour.
- **AMR patches** off shows the base grid (level 0) alone, whole, without the
  refined patches; on again, the patches come back.
- Grid lines and patch outlines lie on the surface (they floated over it in a
  shallow case): lifted by 0.03 % of the model's size, not 0.25 %.
- SFLOW's AMR surface has the **velocity** (magnitude, x, y, z) made of the u, v, w
  it writes; also for a point's time series.
- SFLOW's AMR surface hides dry land by its wet cells (`wetdry`); its `WL` was
  taken for a water depth and kept dry land.

### Another case's geo.dat and place left out

- A case whose control.txt does not read geo.dat (no `G 10 1`) opens without the
  *geo.dat points* and without a background map: a geo.dat and georef.json left in
  the folder by another case (e.g. a home folder used for several cases) are not
  this case's. A map kept for the folder (`LAGOON_map.json`) still opens.

### Multi-block grids

- The Set-up panel has a **Blocks** tab: blocks of curvilinear cells that meet along
  their faces, node on node, for SFLOW and NHFLOW (`G 50 1`, DIVEMesh `R 20 1`).
  Start one block over the domain, draw one, or make the river corridor block 0;
  then, in the 2D top view, drag corners and points, cut edges and add blocks
  outside an edge. Cells go on through the blocks so the faces always match; each
  block is meshed by transfinite interpolation and Winslow smoothing, its wall nodes
  sliding along the walls.
- The faces of a block are walls or open: a discharge in through a -i face, a water
  level at a +i face (`G 54` for the blocks 1.., `B 60`, `W 10`, `F 62` for block 0).
- The tab lists the rules the grid breaks (faces that do not join up or do not
  match, folded cells, block 0's interfaces on part of a face, too few cells behind
  an interface, open faces in the wrong place, ...) and the set-up marks them where
  they are; it draws the blocks, their grids and the quality of the cells. **Make
  grid** waits for the errors, then writes `blocks.dat`, control.txt and ctrl.txt.
- Kept in `blocks.json`; a **Multi-block grid** item of the scene. In a script
  `session.start_multiblock()`, `extrude_block()`, `move_block_vertex()`,
  `set_block_face()`, `make_multiblock_grid()`.
- The catalogue knows `G 50 1`, `G 54` (REEF3D), `R 20` and `R 21` (DIVEMesh).
- Without a GPU, the set-up's placeholder view no longer stops on *North up*.

### Tidy river grids

- The River tab's grid can have its **cross-sections across the river**: straight
  across the line halfway between the banks where the banks allow, the cells along
  each bank evened out (no cell more than 1.2 times its neighbour, none shorter
  than 0.6 or longer than 1.6 times an even one), so it is neither skewed nor
  squeezed. A corridor along the thalweg starts so; **Tidy the grid** (under Follow
  thalweg) makes it so again after dragging, with a little smoothing;
  *Cross-sections* chooses it or the equal lengths along both banks of before.
- A corridor's grid of more than 400,000 nodes was not drawn (so the grid vanished
  after Make grid, the curvgrid.dat one no longer drawn beside it): it is now, up
  to 5 million nodes (every n-th line).
- One grid at a time: while there is a corridor the set-up draws its grid only,
  not curvgrid.dat's as well (which drew two grids after Make grid, and after a
  session was opened again); the River tab says when curvgrid.dat is another grid.
- **Follow thalweg** without F 60: the water at 0 where the bed's heights reach
  below and above 0 (a coast, an estuary), and no bank farther than 2.5 times the
  river's usual half width from the thalweg. On the Elbe at Hamburg the corridor
  follows the river (about 500 m wide) instead of the marshes (12 km).
- The bed from geo.dat is found in a second (only the points round the corridor;
  geo.dat on a regular grid read on it; very many points by their nearest): Make
  grid and Follow thalweg no longer hang on a large geo.dat.

### Turning the model on the map as you look

- The Map tab has **sliders** for the georeference's rotation (about the middle of
  the view) and for turning the domain (about its centre): while one is dragged the
  map and north turn at once (the map made before, turned; nothing fetched or
  written), and the turn is written when it is let go. From the top the view keeps
  north up, so the map stays and the model turns. **North up** sits beside the
  rotation too. In a script: `session.set_rotation(40.0, about=[x, y])`, and
  `session.try_rotation(40.0)` shows a rotation without keeping it.
- *Draw on the map*: the domain's edges and corners can be dragged (the cursor
  shows them); it stays a rectangle, snapped to the cell size.
- After the georeference changes, the map made before is shown turned to the new
  one until the new map is made, instead of the old one as it was.

### River corridors and their curvilinear grids

- The Set-up panel has a **River** tab: lay a river corridor and drag the points of
  its two banks in the 2D top view (12 per bank to start, 4 – 60). The banks are a
  spline through the points (centripetal Catmull-Rom) or a smoother B-spline the
  points pull on. Start one along the domain, draw it over an area, or let it
  **follow the thalweg** of the bed (geo.dat): along the deepest channel from the
  inflow to the outflow side, its banks at the water's edge plus a margin - then
  drag the points. The banks and their points are drawn in yellow.
- The corridor makes the curvilinear grid REEF3D's SFLOW and NHFLOW read with
  `G 50 2`: cells along and across, Winslow smoothing for bends, the bed sloping
  from the upstream end or from geo.dat. The set-up draws the grid as it changes and
  says if cells fold; **Make grid** writes `curvgrid.dat`, `G 50 2` and DIVEMesh's
  logical box. Kept in `corridor.json`; in a script `session.start_corridor()`,
  `move_corridor_point()`, `set_corridor_options()`, `make_corridor_grid()`.
- The corridor is a **River corridor** item of the scene: *Add → River corridor*
  lays one out, *Remove* takes it away (with corridor.json), *Reset* lays it out
  again as it was made (along the domain, over the area drawn or along the
  thalweg), dropping the dragged points. Its points and grid can be switched off.
- A case with `G 50 2` and its `curvgrid.dat` is drawn where its nodes are: the
  domain, its sides and the grid (*Curvilinear grid*), not DIVEMesh's logical box.

### Porous structures and solids in the set-up

- The Set-up panel has a **Porous** tab: add, draw and change the porous structures
  (VRANS) of a case. REEF3D::CFD: boxes (B 270), vertical cylinders (B 274),
  wedges along x and y (B 281, B 282) and plates (B 291), each with its porosity,
  d50, α and β. REEF3D::NHFLOW: boxes, cylinders, spheres and wedges (B 210 –
  B 218), one material for all of them (B 201, added with the first one). *Add*
  puts one in the middle of the domain from the bed to the still water, *Draw*
  drags its plan in the 2D top view; the selected one lights up in the 3D view.
  In a script: `session.add_structure("B 270", [...])`.
- A **Solids** tab beside it does the same for solids: DIVEMesh's boxes, cylinders,
  spheres and wedges (S 10, S 32, S 33, S 51, S 61, S 62 in control.txt, meshed by
  Run DIVEMesh) for every module, and NHFLOW's direct forcing solids (A 581 –
  A 588 in ctrl.txt). They reach from the bed to the domain's top.
- The set-up draws wedges (B 217, B 218, B 281, B 282, A 587, A 588) as wedges,
  and B 274 and B 291 too; the ctrl.txt tab names the values of B 270 – B 291.

### The frame number typed

- The player's frame number can be typed: click it, type the frame and press
  Return (`t = 12.50 s  (frame [25] / 120)`); a number past the end goes to the last
  frame.

### Following a running simulation

- The result no longer vanishes when reloading while REEF3D writes its LAGOON store:
  an output read just as REEF3D appended the next one to the same shard came back
  as missing values (the surface drawn as nothing until the time moved). The
  shard is now read again once its new index is written (milliseconds); one left
  half written is reported as an error instead of drawn as nothing.
- **Reload** (and following a run) keeps the results on screen until each item's
  new frame has been read: the 3D view used to be cleared at once, and stayed empty
  while a large run's frames were read again (for good if a read failed).

### Only the wet free surface

- **Hide dry land** now also works for NHFLOW and SFLOW (their free surface and AMR
  surface): it leaves out the surface over dry cells (`wetdry`), so only the wet
  free surface shows and the bed is seen on dry land. It is on by default, as it
  was for FNPF; switch it off in the item's properties to see the whole surface.

### SFLOW and curvilinear grids in LAGOON stores

- **Curvilinear grids** (REEF3D's `G 50`, NHFLOW and SFLOW) in LAGOON stores:
  format 0.5 keeps where every grid point lies (`xc`, `yc`, SPEC 2.2); LAGOON draws
  the free surface, bed and volume there, cuts slices through the grid's cells,
  and probes the nearest point. The ParaView reader too. The converter leaves out a
  curvilinear run's VTK output (it is on no grid lines): REEF3D writes its store.
- REEF3D writes **SFLOW's** free surface and bed into the store (`P 18`).

### Images of the 3D view

- **File → Export image…**: the 3D view alone, drawn again off screen at the size
  you choose (as on the screen, twice as sharp, Full HD, 4K or 8K wide, a width in
  pixels, or a width in cm at a print resolution), lines, markers and text keeping
  their share of the image; the time and colour bars on it if you like; PNG, JPEG
  or TIFF (the dpi kept). In scripts: `render_image(...)`; `render_session` and
  the films' `OffscreenView` take a `scale`.

### The bed next to the coast

- **No flat 1 m next to the coast**: a download's bed between the coastline and
  the sea source's trusted depths (1.5 of its cells out) is made again: *Near the
  coast* in the Map tab, *A beach profile (Dean)* (A x^(2/3), bent to meet the
  sea's depths; the default), *The smoothest bed* (creeks, harbours, mudflats) or
  *At most 1 m deep* as before. *Trust the sea from* also makes ETOPO's and GEBCO's
  flat shallows again (`make_geo_dat(..., nearshore=, dean_a=, trust_depth=)`).
- **Files of one's own over a download**: surveys, chart soundings (their zero
  below mean sea level), intertidal or coastal terrain models, laid over the
  download and blended in at their edges (*Over it*, `overlays=`).
- **ICESat-2's nearshore soundings**: NASA's ATL24 files, or downloaded for the
  domain with an Earthdata login (*ICESat-2 soundings*, `icesat2=True`), guide the
  profile near the coast. Reading them needs h5py (now in `lagoon-viz[geo]`).
- **A shallow coast is the sea, not a polder**: with no sea 10 m deep in the domain
  (Mumbai's west coast), the sea was taken for low ground behind dikes and kept at
  Copernicus' 0 m; Copernicus' water at 0 m where the sea source has the sea now
  joins it to the sea.
- A geo.dat made before is made again with the 1 m of before (*Make geo.dat
  again*); its recipe keeps the new settings.

### Satellite maps outside Europe

- **Sentinel-2 (satellite)** (was "Sentinel-2 2017"): the 2017 mosaic has images of
  Europe only (elsewhere a white land and a blue sea, so Mumbai showed none); outside
  Europe the map now comes from the 2016 world mosaic (also CC BY 4.0). Sessions,
  scripts and case folders with the old name keep working.

### Finding what is slow

- **Help → Record a performance report**: counts what every thread of LAGOON does
  while you use it; stopped, it saves a plain text report (per thread, where the
  time went), to send when LAGOON is sluggish.
- macOS: LAGOON started from Terminal (`setup_lagoon.command`) had no menu bar and
  no Dock icon and ran slowed down as a background process; it is now a regular
  application, brought to the front, with App Nap off while it runs.

### geo.dat as fine as the data

- **Resolution** in the Map tab: geo.dat as DIVEMesh's cells (B 1), *the finest the
  data has* (Kartverket's 1 m in Norway, Copernicus' 30 m on land, EMODnet's 115 m;
  a file's own cells or point spacing), or every so many metres; the tab says what
  the finest is over the domain and about how many points it makes. *Most points*
  (4 million by default, 0: no limit) keeps geo.dat to a size of your choice.
  In scripts `make_geo_dat(..., spacing="finest", most_points=...)`.

### Iso-surfaces and iso-volumes of the right data

- **Made of the data selected**: with a volume (or a slice or iso item of it)
  selected, a new iso-surface, iso-volume, slice or streamlines is made of that
  volume, not the case's first; with the free surface or the bed selected, an
  iso-surface or iso-volume of that surface. *Dataset* lists what each can show.
- **On the free surface and the bed**: an iso-surface is the line where the
  variable has the value (eta = 0: the still water line; depth contours), an
  iso-volume the part of the surface in the range; in 2D just over their surface.

### The map with the results

- **A case opened again has its background map**: the map is kept with the case
  (`LAGOON_map.json`: map, margin, placement, opacity, shown or not), so its
  results opened anew show it too. A georeferenced case that keeps none opens with
  the place's best map; a map taken away stays away.

### The coast of downloaded bathymetry

- **The coast where Copernicus' 30 m land has it**: *Best available* no longer lets
  EMODnet's 115 m or ETOPO's and GEBCO's 450 m cells smear the coast. Land takes
  Copernicus' heights, the sea the coarse depths held below zero next to the coast
  (0.1 m, deeper by 2 cm per metre, to 1 m), polders behind dikes their own heights.
- **EMODnet on mean sea level**: *LAT below MSL* in the Map tab (and
  `make_geo_dat(..., lat_below_msl=...)`) moves EMODnet's depths, measured below
  the lowest astronomical tide, onto the land's zero.

### geo.dat follows a turned model

- **geo.dat made before the model was turned** (or moved on the map, given another
  CRS or a larger domain) no longer fits: it is in model coordinates, and DIVEMesh
  meshed the bed as it lay before. LAGOON keeps how geo.dat was made
  (`LAGOON_geo.dat.json`); the Map tab says when it no longer fits, *Make geo.dat
  again* makes it from the same source and settings, and *Run DIVEMesh* asks to
  do that first (`session.geo_dat_state()`, `session.remake_geo_dat()`).

### Maps away from Europe

- **North up is true north**: the view turns the map north up wherever the case
  is, taking in its CRS's turn (grid convergence) at the middle of the domain;
  *North up* now turns a view whose map was not north up (e.g. Mumbai in a
  Norwegian UTM zone). A model lined up with a UTM grid away from the zone's
  meridian lies a few degrees turned in the north-up view, as it does on the map.
- **A place far from the case's CRS gets its own UTM zone** (WGS 84 outside
  Europe): Mumbai found for a case set up in Norway no longer keeps UTM 33, whose
  map there is turned and stretched.

### Legends

- **Each item's colour bar**: on or off, its title (`$\eta$ [m]`), how its numbers
  are written and how many ticks it has (*Colour bar*, *Bar title*, *Bar numbers*,
  *Bar ticks*); the 3D view, films and figures follow them.
- **View → Legend…**: where films put the colour bars and the time (a corner, or no
  time), the bars' length and thickness, the text size, a box behind them; the 3D
  view's bars on or off. Kept with the session (`session.set_legend`). Films made
  by scripts get the time and the colour bars too (`write_movie(..., legend=True)`).
- **Figure editor**: a panel's legend inside, outside right, above, below or off,
  its columns, text size and frame; lines left out of it; a 3D view's colour bars
  under, right of or inside the image, and their length.
- **Plots panel**: line names (`P1 = gauge 1`), the legend above the plot, in it or
  off, values at the cursor or not; the figures made from the plots use the names.

### The sea at the case (NORA3, NorKyst)

- **Sea tab** in the Set-up panel: MET Norway's hindcasts at a georeferenced case,
  read from thredds.met.no. *Find storms* lists the largest wave events of NORA3
  (from 1959) at the wave generation side; one chosen sets the time window.
- **The conditions as time series**: NORA3's Hs, Tp, direction and wind and
  NorKyst's water level and current (from 2017-02-20) over the window, as items,
  their tables in the case's `LAGOON_Sea` folder (directions also in the model's
  frame, for B 105).
- **Wave spectrum for REEF3D**: NORA3's 2D spectrum at the storm's peak as
  `spectrum-file-2d.dat`; ctrl.txt's wave generation set to it (B 85 11, B 92 31,
  B 93, B 105, B 130 1).
- **Boundary hydrographs**: NorKyst's water level and discharge along the sides of
  the domain as `hydrograph_FSF_<n>.dat` and `hydrograph_Q_<n>.dat`, with the
  patches in ctrl.txt (B 440, B 421, B 422).
- In scripts: `find_storms`, `sea_conditions`, `write_spectrum`,
  `write_boundaries`.

### Print-outs and several cases

- **Slices for every case**: with several cases open, new slices, iso-surfaces,
  iso-volumes and streamlines cut the case of the selected item (else the first
  case with a volume), not always the first case; putting a slice on another case
  moves it into that case's volume when its plane would miss it.
- **NHFLOW and FNPF set-up grid as ParaView shows it**: REEF3D scales DIVEMesh's
  heights to σ and stretches them from the bed to the still water (F 60); the
  *DIVEMesh grid* item, its partition planes and the domain are drawn there, the
  levels spaced as DIVEMesh spaced them, whatever heights B 10 gives.
- **REEF3D's names**: wave profiles are *Free surface lines* (P 52); the time
  series are named as the User Guide names the print-outs: Velocity probe, Point
  probe, Pressure probe, Force box, Morison force, Run-up gauges, Cylinder run-up,
  Bed level gauges, Wave gauges (theory), ...
- **More print-outs read**: the probes' tables headed `t` (NHFLOW's velocity and
  pressure probes, FNPF's, CFD's point probes, SFLOW's depth-averaged probes),
  CFD's pressure probes (no header), NHFLOW's run-up gauges (no time in the
  header), the bed level and bed shear stress gauges (`REEF3D_*_Sediment`), the
  wave theory's time series (`REEF3D_Log-Wave`), free surface lines along y (P 56,
  `WSFLINE_Y`) and NHFLOW's time-averaged free surface lines (P 146, P 147).

### Large cases

- **Streaming**, a fourth *View → Memory use* mode for very large cases (100
  million cells and more): frames are read as they are shown and few are kept;
  while playing or dragging the timeline, free surfaces from a LAGOON store of
  more than 2.5 million points are read at every 2nd, 3rd, ... grid line, and at
  full detail as soon as the time stands still. Films and stills are always at
  full detail. `LAGOON_MEMORY=streaming` for `lagoon-render` and scripts. Opening
  a case of more than 5 million points a frame in another mode, the status bar
  suggests it.
- **Performance (in memory)** reads the whole play range ahead while playing
  when it fits its budget, so playing runs from memory from the second time round.
- **Reading ahead within the budget**: playing and films never read further ahead
  than the frame cache holds; frames of 300 MB read eight ahead into a 1 GB cache
  used to push out each other before being shown, and were read again.
- **Switched-off items are not read**: the volume a case opens with (switched
  off) was read with every frame while playing and filming.
- **Faster frames from LAGOON stores**: the normals of a surface in single
  precision on several threads (10x faster), points and triangles made in place,
  the blocks of an array decoded without threads within threads, fields that are
  the same in every output (FNPF's still water depth, its coastline) read once,
  and the variables read while the points are made. A frame of the 1.85 million
  point FNPF case: 0.44 s → 0.23 s; of a 10 million point surface: 2.5 s → 0.8 s;
  the first frame 8 s → 2 s (the colour range sampled from tiles, not whole
  outputs).
- **AMR with thousands of patches**: the cells a finer patch covers are found
  from the overlapping patches only, the normals from each grid's slopes: a frame
  with 3000 patches 20 s → 1.7 s.
- `tools/benchmark_large.py` writes a synthetic store of any size and times
  opening, reading, showing and playing it.

### Fixes

- **Only the case's own solids**: a `REEF3D_Solid.vtp` another case's DIVEMesh
  run left in the folder (e.g. a monopile case run before an FNPF case in the
  home folder) is no longer opened as a structure. The solids are passed over
  when `control.txt` has no solid commands, when DIVEMesh has run since without
  writing them, or when they lie outside the domain of the run shown (run log);
  solids older than `control.txt` are built from it. DIVEMesh's left-over bed
  likewise.
- **No crash when opening a large case**: Python's garbage collector ran in a
  loader thread while the window deleted a panel's widgets and walked a half-deleted
  Qt object (a segmentation fault in `SbkObject_tp_traverse`). It now runs on the
  GUI thread only.

### Rendering

- **North in 3D**: turning a georeferenced model (*Turn*, Shift + drag) turns the
  3D view with it about the model's middle, so the background map stays where it
  is and the model and its grid turn, as in the 2D view.
- **North up** is a button (and ++n++) that turns any view, 2D or 3D, so north
  points up the screen (the model's y without a georeference); it was a switch
  that did something only from the top and for a turned model.
- **White water in Cycles**: *View → White water in Cycles* (none, light, medium,
  heavy) and the export dialog choose how much foam, spray and bubbles path-traced
  stills and films show; medium, the new default, is about half the white water
  of before (heavy). `--white-water` for `lagoon-render`, `foam="light"` in scripts.
- **Dragging the timeline** is smooth again: a time step no longer draws again
  what does not change with time (the bed, solids, geo.dat's points, the set-up,
  the background maps).

### Slices, iso-volumes and grid lines

- **Iso-volume** (*Add → Iso-volume*, a button in the toolbar): the part of the
  volume where a variable lies in a range, drawn closed (the iso-surfaces at both
  bounds and the volume's outside clipped to the range); a CFD run starts with
  phi ≥ 0, its water. `session.add_iso_volume("phi", 0.0, 1.0)`.
- **Grid lines** on the free surface, the bed and the volume (*Grid lines*: off,
  dark, white): the edges of their cells, from the VTP/VTU files or a store's grid.
- **The outer surface of volumes faces outwards again** (the grid lines of slices
  had replaced the cell faces it is made from: two of a hexahedron's faces turned
  inwards, shading them dark).
- **Grid lines** on slices: the edges of the cells the slice cuts (dark or white),
  from the VTU cells or straight from a LAGOON store's grid.

### Colours

- **Strong colours again**: the automatic range is again the 1st to the 99th
  percentile, symmetric around zero when the values change sign (as before 9
  October); *Range from → lowest to highest* gives ParaView's range.
- **Range [%]** in the properties of every coloured item: the automatic range's
  min and max times a percentage (95 %: 0.95 × min to 0.95 × max); *Fit range to
  this frame* uses it too. `session.set_property(item, "range_percent", 95)`.

### Speed or memory

- **Large cases open and play faster again**: grid lines are made only when they
  are switched on (they were made for every surface and volume as it was read: 4 s
  for a 1681 × 1101 free surface, at every opening and reload, and for every frame
  of a store's volume); a store's surfaces take their normals from the grid's
  slopes (ten times faster than from the triangles); the colour range samples a
  store's variable alone, without points and normals.
- **View → Memory use**: *Performance* (frames kept up to a quarter of the
  computer's memory, more read ahead, more threads), *Balanced* (as before) or *Low
  memory* (256 MB of frames, little read ahead, a volume's cells not kept: large
  cases fit). Kept for the next start; `LAGOON_MEMORY` for scripts and
  `lagoon-render`.

### Opening output

- **SEASTATE**: its maps of the sea state (`REEF3D_SEASTATE_VTP`) open as a *Sea
  state* item: Hs on the rainbow map, arrows of the mean wave direction, dry land
  left out; every parameter it writes to colour by, and vectors made from them
  (wave direction, Hs along it, wind, wave force, Stokes transport). Its AMR
  output opens as an AMR surface coloured by Hs, with SEASTATE's levels and times
  (its FieldData in the Piece, the time as TIME).
- **Results opened from the set-up are shown**: opening a case that has results
  while LAGOON is in the set-up (a case set up in LAGOON, then run) switches to the
  results; before, its free surface and bed were opened but not drawn.
- **File → New case** in a LAGOON store (`REEF3D_*.lagoon`) is refused: it wrote
  `control.txt` and `ctrl.txt` into the store.
- **File → Open output file** lists a folder's files grouped into series, as
  ParaView does (`REEF3D-NHFLOW-FSF-..pvtp`, with the number of files, their
  numbers and size); the pieces of parallel output are left out. Opening a series
  opens it with its case.

### Maps and the place of a case

- **A case started on the map**: *File → New case from map…* finds the place (a
  name from Kartverket or OpenStreetMap, or latitude, longitude), starts a draft
  case there with a domain and a map; *Create case…* puts it in its folder when
  it is ready. `session.new_case_from_map(...)`, `place_case(...)`,
  `create_case(...)`.
- **Place search**: a name as typed, else names beginning so, else alike (a
  misspelling); *Nidelva, Trondheim* (name, municipality) narrows it; the places
  near the case come first, towns and fjords before farms.
- **Georeference**: a case's `georef.json` (CRS, origin, rotation, vertical datum)
  says where its model coordinates lie; *Set-up → Map* edits it (*Find* a place
  by name or latitude, longitude), `session.set_georef(...)`, `session.turn_model(...)`.
  LAGOON transforms WGS 84, ETRS89, Web Mercator, UTM and NTM itself, any CRS with
  pyproj (`pip install "lagoon-viz[geo]"`) ([Maps](guide/maps.md)).
- **Background map** item: Kartverket's maps and nautical chart, Sentinel-2
  cloudless (satellite), OpenStreetMap, a tile server or a GeoTIFF of yours, warped
  into the model's frame and drawn under the results and the set-up in the 3D and
  2D views, figures, films and the set-up sketch, with the credit its source asks
  for. Tiles are cached on disk. In the 2D top view the map follows the view
  (finer when zoomed in, the new area when zoomed out or panned).
- **The domain on the map**: drag it in the 2D view (B 10), Shift + drag turns the
  model on the map.
- **Bathymetry from the web**: *Make geo.dat* needs no file: Kartverket's
  national topobathy model (Norway, land and sea), EMODnet's terrain model
  (European seas), the Copernicus DEM GLO-30 (land, the world, 30 m), NOAA's
  ETOPO 2022 and GEBCO 2020 (the world, 450 m) are downloaded for the domain, the finest first;
  `session.make_geo_dat("best")`. With no case open the Map tab starts at
  Trondheim on Kartverket's map.
- **geo.dat points** item: the points of a case's `geo.dat` as DIVEMesh reads
  them, a dot each coloured by height, with their number, spacing, extent and
  heights in the properties; a set-up item with a check box of its own in each
  mode, drawn again when *Make geo.dat* writes the file. (The *Case set-up* item
  no longer draws them in its *Bed* group.)
- **Bathymetry to geo.dat**: a GeoTIFF, ASCII grid or x y z soundings interpolated
  (TIN, inverse distance, nearest) onto a grid over the domain and written as
  geo.dat in model coordinates with G 10 1; `session.make_geo_dat(...)`.
- LAGOON now needs SciPy and Pillow (both were there with Matplotlib's usual
  installs).

### LAGOON format 0.4

- The root attribute `georef` (section 1.2) and the run record's `georef`
  (RUN.md); `lagoon_format.geo` reads, writes and transforms it; `Store.georef`,
  `StoreWriter.create(georef=...)`, `Run.georef`. `lagoon-convert` copies the
  case's georeference into the stores it makes. lagoon-format 0.4.0.

## 1.0.0rc4 (fourth release candidate)

The fourth candidate for 1.0: the set-up sketch with room for its tables, also as
a narrow figure, and without the files other cases left in the folder.

### Case set-up

- **Set-up sketch**: narrow figures take the facts and the legend in one column,
  and the tables no longer overlap or squeeze the views; *Export figure* makes a
  set-up at least a column and a half wide (140 mm). A geo.dat, bed or solid left
  from another case in the folder is not drawn.

## 1.0.0rc3 (third release candidate)

The third candidate for 1.0: the set-up of a case beside its results (the input
files edited in LAGOON, DIVEMesh run from it, its grid shown), REEF3D's own
LAGOON stores read as they grow, colours scaled as in ParaView.

### Case set-up

- **Set-up and results**: two buttons in the toolbar (*View → Set-up*, *View →
  Results*) switch between the input files of the cases and what the runs wrote.
  The set-up leaves the results out and rests the timeline; set-up items keep a
  check box of their own in each mode. A case that has not run yet opens in the
  set-up. `session.set_mode("setup")` in scripts; saved with the session.
- **File → New case…** starts a case in a folder (`control.txt` and `ctrl.txt`
  begun with a comment line) and opens it in the set-up.
- **A case that has not run yet** opens as its set-up from the input files
  (`control.txt`, `ctrl.txt`, `geo.dat`): DIVEMesh's solids as a structure and a
  *Case set-up* item ([Case set-up](guide/setup.md)).
- **Case set-up item** (also over a case with results, there switched off): the
  domain, the kinds of its sides (C 11 – C 16), the still water level (F 60),
  relaxation zones (B 96, B 107, B 108), wave direction, focus point and
  wavemakers, wave gauges and lines, probes, sections, force boxes, Morison
  cylinders, floating bodies with their centre of gravity and moorings, direct
  forcing and porous structures (A 581 – A 589, B 210 – B 270), regions, the
  bed's topo objects and geo.dat points; gauges and probes numbered as in the
  output files; each group can be switched off. Beside results, `ctrl.txt` may be
  REEF3D's copy in `REEF3D_Case`, and without `control.txt` the domain is the
  results' extent.
- **Set-up panel**: `control.txt` and `ctrl.txt` edited command by command: the
  commands by section, the selected one's values with what the user guide says
  (default, modules, choices), its signs lit in the 3D view; *Add* by number or
  words, *Remove*, the whole file as text. What REEF3D or DIVEMesh would stumble
  over is marked. Each change is an undo step and a script line
  (`session.set_input`, `add_input`, `remove_input`); *Save* writes the files,
  comments and order kept.
- **Run DIVEMesh** from LAGOON (`session.run_divemesh`): `control.txt` is saved,
  DIVEMesh runs in the case folder with its output in the panel, and its grid,
  solids and bed show in the set-up. The program is found as `LAGOON_DIVEMESH`,
  on the PATH or in `~/Codelite/DIVEMesh/bin`, or asked for once.
- **DIVEMesh grid** item: the grid lines on the faces of the domain (every n-th of
  a fine grid), the MPI partition planes; before DIVEMesh has run, the uniform grid
  of `control.txt`; cell counts and sizes in its properties.
- **Set-up sketch**: *File → Export figure → Case set-up* and `lagoon-setup CASE
  [OUTPUT]` draw plan and side view with a legend; `--describe` prints the main
  facts of the input (domain, grid, sides, waves, what does not fit together).
  `lagoonviz.core.data.setup.read_setup` gives the same in a script. The plan
  shows the bed in colour (geo.dat or the results' bed) with the coastline, the
  side view a section with the bed and the water; DIVEMesh's solids filled,
  relaxation zones hatched, inflow and outflow written beside their sides; a
  table of the main facts; for a refined grid (G 1) its boxes (G 10) and a table
  of the levels with about how many columns each has, against a uniform grid.
- **Mesh refinement boxes** (ctrl.txt G 10, G 11) in the *Case set-up* item; the
  σ-grids of FNPF, NHFLOW and SFLOW reach from the bed to the still water when
  B 10 gives placeholder heights.
- **The commands of both programs** (`lagoonviz.core.data.controlfile`): every
  command of `ctrl.txt` and `control.txt` with its title, values, choices and
  default, from the REEF3D and DIVEMesh user guides and the programs' readers
  (`tools/command_catalog.py`); input files are read and written back line by
  line, comments and order kept.
- Back in the results, the Set-up panel makes way for *Properties*.

### The 3D view and the scene

- **The bed in the 3D view** is LAGOON's light sand again in the cinematic looks
  (the dark rock stays in path-traced renders); the sliders in *Properties*
  (vertical scale, arrow length) have no play-range stripes.
- **Iso-surface** in the toolbar, beside *Slice*.
- **Automatic colour range** from the lowest to the highest value, as ParaView
  (it was the 1st to 99th percentile, symmetric around zero). Values all alike
  (a flat bed at the start of a scour run) no longer fix it; slices and
  iso-surfaces widen it to the frames shown, so a bed that scours later keeps
  its colours.
- **Opening a case** also adds its run's volume, switched off (*Volume* in the
  toolbar shows it).

### Fixes

- **A LAGOON store opened on its own** (`REEF3D_FNPF.lagoon`) showed nothing when
  its folder also held other output that could not be read: its frames were read
  from the whole folder instead of the store.
- A run that wrote only its volume (CFD) opened without DIVEMesh's solids.
- With DIVEMesh's solids in a case, the timeline went by output numbers instead
  of the run log's seconds (the free surface of a store showed the wrong output).
- `.pvtp`/`.pvtu` files whose pieces are gone (an earlier run's, the pieces
  removed by a run with P 18 1) are left out instead of stopping the case.
- An empty `.lagoon` folder (REEF3D has not written into it yet) says so.
- `lagoon-format` 0.3.1: the run log check takes each output stream's times on
  their own (a store counts its volume output only at the next one).

## 1.0.0rc2 (second release candidate)

The second candidate for 1.0: path traced pictures as ÆgirFrames renders them,
and faster; the 3D view in the same light; foam and spray; DIVEMesh solids; a
play range on the timeline; the sun where you want it; Turbo as the rainbow.

### Path tracing with Blender's Cycles

- **As ÆgirFrames renders**: clear water is tinted glass seen by the camera only
  (light and shadows pass through it to the bed), with a faint haze; the Open
  ocean, Wave flume and Diorama looks are a model floating in ÆgirFrames' sky
  picture (MIT, NTNU), which lights it, turned so its sun stands in the sun's
  direction, with Blender's AgX as it is. A bed in its default colour is
  ÆgirFrames' dark rock in Wave flume and Diorama; structures and bodies in their
  default colours are ÆgirFrames' red, half metallic and matte. Colours you choose
  are kept.
- **Open ocean** dresses a coast as land by its height above the still water
  level and its slope (sand under water, wet sand, dry sand, grass and heath,
  rock where it is steep) with fine relief; at the sides of the domain the land
  is cut off in rock down to a base and the water ends in clear walls, with small
  wind ripples, and the water thins out at the shore with broken foam off the
  beach.
- **Foam, spray and bubbles**: white water born where REEF3D flags breaking, on
  sharp fast crests and where the surface flow traps air, then spray flying, foam
  drifting and fading, bubbles rising (diffuse particles after Ihmsen et al.
  2012, scaled to the case), rendered as point clouds. *Foam and spray* in the
  export dialog, `--no-foam` on the command line.
- **Faster films, same pictures**: meshes whose triangles stay from frame to frame
  are moved in place instead of built again; materials alike within 3 % are
  shared and made when first used; smooth surfaces are subdivided (up to twice,
  for smooth crests) only as far as the picture can show; broken triangles are
  dropped on export, so Blender no longer checks every mesh: about three times
  faster in a test on a Mac. Each frame's line in `blender.log` says how long
  building and rendering took.

### The 3D view

- **As Blender renders it**: Open ocean, Wave flume and Diorama show the same sky
  picture in the 3D view (tone mapped as Cycles shows it, turned to the sun),
  lighting the model and reflected by the water, the sun at the picture's height;
  the same dark rock and red; Open ocean and Diorama stand on a block.
- **Diorama** look: the model on a stand, the bed a solid block, the water
  see-through with sides down to the bed. **Diorama classic** keeps it as it was
  first: a blue backdrop, LAGOON's own soft sky and a block of sand.
- **2D view lit as the 3D view**: from the top the items are still drawn flat and
  seen straight down, but shaded with their own shapes' normals in the same look
  and sun, so waves, the bed's relief and the water's glint read as in 3D; the
  headlamp no longer shines straight down (which laid a washed-out glare over
  every flat face).
- **Sun**: *View → Sun...* sets where the light comes from (direction and
  height); the 3D view, films and Cycles renders use it, the sky turns along, it
  is saved with the session and scripts set it with
  `Session.set_sun(azimuth, elevation)`.
- **Rainbow is Turbo**: the rainbow colour map is now Google's Turbo, as in
  SEASTATE's maps (blue through cyan, green and yellow to red, without Turbo's
  darkest ends, yellow and orange given more of the range than green), in place
  of the Tecplot-like rainbow; its smooth lightness shows no false bands. Saved
  sessions and scripts that name `rainbow`, `turbo` or `jet` get it.

### Installing

- **A Mac app**: `LAGOON.app` in a DMG with Python and LAGOON inside, nothing to
  install (Apple silicon); its program also runs `render` and `convert`. Built by
  `packaging/macos/build_app.sh`, signed and notarized when a Developer ID is set
  up (RELEASING.md).

### Runs and the timeline

- **DIVEMesh solids**: a case shows its solids (a monopile, a breakwater, the
  blocks under a beach) as a structure, read from DIVEMesh's
  `DIVEMesh_Paraview/REEF3D_Solid.vtp` or, without it, built from the S commands
  of `control.txt`; their faces in the bed are left out.
- **Play range**: two stripes beside the timeline's slider mark where playing
  starts and ends; dragged, they restrict playback, the export dialog and films
  to a part of the run (saved with the session, `Session.set_play_range`). A
  **repeat** button loops the range, or plays it once.
- **Removing a case removes its items**: its surfaces, volumes, slices, time
  series and the other items that show it go with it (one undo step).
- **A store opened on its own** shows only its solver's run (no gauges of other
  runs in the same folder); a store REEF3D has only just begun says it has no
  outputs yet instead of opening something else.
- **Opening REEF3D_Case opens the case**: REEF3D's own folder (the run log and
  control files) opened only the wave gauges; it now opens the whole case, named
  after the case folder.
- **Run log of outputs in a store** (`lagoon-format/RUN.md`): outputs REEF3D
  writes only into its store (`P 18 1`) are listed as streams of format `zarr`
  with the `group` in the store; times increase per stream (the store counts its
  volume at the next one), and `python -m lagoon_format.run` checks them that way.

## 1.0.0rc1 (first release candidate)

The first public release of LAGOON, the post-processor of REEF3D, as a candidate
for 1.0: everything of phases 0 to 5 below.

- **Open** REEF3D runs: NHFLOW, FNPF, SFLOW and CFD output (VTU/VTP, parallel
  pieces), AMR surfaces, wave gauges, wave profiles, 6DOF, forces, moorings,
  particles, DEM and ice; follow a running simulation; the run log.
- **Show** free surfaces, beds, volumes, slices, iso-surfaces, streamlines,
  vectors and contours in a GPU viewport with Blender-like navigation, linked to
  time series and spectra; compare two runs side by side; a full screen viewer.
- **Store** runs in the LAGOON format (`lagoon-format` 0.3, Zarr v3): several
  times smaller and faster to read, written by `lagoon-convert` or by REEF3D
  itself, read by LAGOON and by the ParaView plugin.
- **Publish**: paper figures in a journal's style from templates (time series,
  spectra, wave profiles, 3D views, panel letters and notes); films with camera
  keyframes and orbits; cinematic looks, and path-traced stills and films with
  Blender's Cycles.
- **Script**: every action goes through `Session`; *Export script* writes a
  runnable Python script, and `lagoon-render` renders sessions, scripts and
  cases without a screen.

Install with `pip install lagoon-viz` (Python 3.11 to 3.13; macOS, Linux,
Windows). Documentation (user guide, scripting, command line, the Session API, the
format specification) at https://reef3d.github.io/LAGOON/, built with MkDocs from
`docs/` (`pixi run docs`), its pictures made from an example run by
`tools/docs_images.py`.

## 0.5.0.dev0 (phase 5, cinematic rendering)

- Cinematic looks (*View → Viewport look*, `lagoon-render --style`): **Open
  ocean** (a sky with a low sun, reflected by the water), **Wave flume** (a lab
  hall with rows of ceiling lights) and **Underwater** (blue depth fog, Snell's
  window overhead). Physically based materials (metallic-roughness): smooth water
  that reflects its surroundings, sand and rock with a fine grain (tiled normal
  maps), concrete, steel, ice, wood (the material property of bodies, structures
  and DEM elements). The surroundings are generated (`lagoonviz.render.cinematic`,
  cube maps from the direction of each texel), nothing to download. The
  engineering looks (studio, ocean) are unchanged.
- Camera keyframes: the key button on the timeline (or *View → Camera path →
  Add camera keyframe*, Ctrl+K) keeps the 3D view at the current time; the
  slider marks the keys. With the camera path on (the button beside it), the 3D
  view and exported films follow a smooth path through the keys: positions on a
  Hermite curve with the keys' own spacing, rotations on aligned quaternions,
  field of view and zoom alike, easing in and out at the first and last key.
  Keys are saved with the session and written by *Export script*
  (`session.add_camera_key(time, state)`); `lagoonviz.core.camera_path` does the
  interpolation. The easing at the ends is done in time, so the path keeps its
  shape there. *Orbit around the scene* (`session.orbit_camera(degrees)`) makes
  the keyframes of one turn around the middle of the data over the timeline.
- Path tracing with Blender's Cycles (*File → Export animation → Renderer*,
  `lagoon-render --engine cycles`, `lagoonviz.render.pathtrace.path_trace`):
  stills and films of the 3D view in a cinematic look, rendered by headless
  Blender as a separate process; Blender is never opened, and LAGOON never imports
  it. LAGOON writes the scene (triangles per frame with the colours mapped, lines
  as thin tubes, particles as small spheres, the camera of each frame from the
  camera path, materials, the look's surroundings as an HDR panorama, the sun,
  fog around the scene under water); `blender_cycles.py` builds and renders it
  (GPU when there is one, denoised, AgX). Water refracts and lets the sun through
  to the bed. Frames are kept with a key of their data, camera and settings, so a
  stopped film goes on where it stopped. Needs Blender 4.2 or newer. Tuned for
  speed: 64 samples by default (denoised), adaptive sampling, few light bounces
  (light crosses the water sheet once or twice), indirect light clamped. Clear
  water goes to Blender as a closed body of water (surface, walls, floor) that
  refracts, reflects and absorbs light with depth, with fine ripples on it. *File →
  Render still with Cycles* path traces the 3D view as it is.

## 0.4.0.dev0 (phase 4, figure studio)

- Paper figures in the figure editor (phase 4 complete): wave profile panels (η
  along the WSFLINE lines at a chosen moment, FNPF's wave theory dashed) and 3D
  view panels (the view taken as it is, with its camera, time and look, or from
  the top with axes in metres; colour bars under the image) next to time series
  and spectra; a grid of columns in which a panel may span several; panel letters
  (a), (b), ...; per panel a title and notes (text or `$LaTeX$`, placed with
  "x, y: text"). Templates keep all of it; `template_figure` draws it (a view
  that cannot be rendered is left out and named), `render_view` renders the 3D
  view at a moment and camera and puts the session's view back.

- AMR output of REEF3D (FNPF, NHFLOW and SFLOW with `A 270`): `REEF3D_<SOLVER>_AMR`
  (a `.vtm` per output, a `.vtr` per rank and patch) opens with the case as an
  *AMR surface* item: the leaf surface (each grid on its node lattice, without
  the cells a finer patch covers), coloured by any field or by `level`, the
  borders of the refined patches drawn over it (dark, white or off), vertical
  scale, dry land hidden, contour lines, the probe from the finest grid. It
  takes the place of the run's free surface, whose level 0 it is.
  `lagoonviz.core.data.amr` reads the files.
- LAGOON format 0.3 (`lagoon-format` 0.3.0): AMR surfaces (SPEC.md section 11),
  the grids of every output one after another (a grid table, node coordinates,
  cell fields), written by `lagoon-convert` (`--outputs amr`) and by REEF3D with
  `P 18` (patch 0013); read by LAGOON, by `Store.amr` and by the ParaView plugin
  (rectilinear grids, covered cells hidden). On a synthetic 4-rank case the
  store is 13 times smaller than the ASCII `.vtr` files.

- *File → Export figure* (Ctrl+Shift+P): the plots, the wave profiles or the 3D
  view as a paper figure, drawn again with matplotlib: journal widths (90, 140,
  190 mm or any), fonts in points, PDF/SVG/EPS (editable text) or PNG/TIFF at a
  given resolution, axis labels with units, $LaTeX$ in labels (mathtext, or a
  LaTeX installation). The 3D view is rendered off screen at the figure's
  resolution, with a colour bar per coloured item; in the 2D top view with x and
  y axes in metres. A preview in the dialog. `lagoonviz.render.figure` does the
  same from Python.
- Fix: range min and max can be typed while the range is automatic (typing
  fixes the range).
- House styles for figures: REEF3D (sans serif, REEF3D blue and red first, thin
  lines), Journal (serif; black first) and Presentation (large text, thick
  lines, a grid); a style sets fonts, line widths and line colours, the dialog
  can still change the font.
- Figure templates: wave spectra of the plotted gauges (Welch, Hann windows; the
  legend gives Hm0 and Tp; a time window to leave out the start), and a
  comparison of a plotted line with measurements from a text or CSV file
  (computed line, measured points, RMSE, bias, correlation r and Willmott's
  skill d). `lagoonviz.core.analysis` has the numbers (spectrum,
  wave_parameters, compare, read_measurements).
- *File → Figure editor*: a figure built by hand. Drag time-series columns of the
  open cases (or of measured files) onto panels, or double-click them; time and
  spectrum panels, stacked; per line a label, colour, line style, marker and
  width; per panel the y label and range, a log axis, a time window and the
  statistics against the measured line; the figure's style, width, height, font
  size and title. The preview is drawn again after each change. Figures are kept
  as templates (`*.lagoonfig`, JSON) that name lines by file and column, so the
  same template draws the same figure for another run of the set-up; measured
  files next to the template are kept relative. `lagoonviz.core.figure_template`
  and `lagoonviz.render.figure.template_figure` do the same from Python.
- The recorded script (*File → Export script*) has the outputs too: each figure
  (Export figure, the figure editor), film and screenshot made is written into
  it after the change it followed, as the `lagoonviz.render` calls that make it
  again. They run when the script is run (`python script.py`), behind
  `MAKE_OUTPUTS`, so `Session.from_script` and `lagoon-render` still only rebuild
  the scene. In the script a screenshot is the 3D view, and films have no time
  and colour-bar overlay (drawn with Qt). `lagoonviz.render.script` writes the
  code; `Session.record_output` keeps it.

## 0.3.0.dev0 (phase 3, LAGOON format)

- LAGOON format 0.2 complete: `lagoon-format` 0.2.0 (SPEC.md 0.2, no longer a
  draft) and a user guide, `lagoon-format/GUIDE.md`: making stores (REEF3D's
  `P 18`, the converter), opening them (LAGOON, ParaView, Python, zarr-python) and
  the `P 18` text for REEF3D's user guide.
- LAGOON format 0.1 (`lagoon-format/SPEC.md`): one Zarr v3 store per run, one
  group per output (volume, free surface, bed), one block per MPI rank. σ-grids
  keep x, y and σ once and per output only the fields and two heights per column
  (`z_bed`, `z_surface`; `z_offset` for levels off their σ, empty for FNPF and NHFLOW).
  Chunks: shards of 16 outputs per block, inner chunks of one output, a few levels
  and a 64 × 64 tile; byte shuffle + gzip level 1. Readable with zarr-python and
  xarray.
- `lagoon_format.store` (reader and writer) and `lagoon_format.zarr3` (a small
  Zarr v3 implementation, NumPy and the standard library only; parallel chunk
  decoding).
- `lagoon-convert CASE` and *File → Convert to LAGOON format*: the case's VTU/VTP
  output to `REEF3D_<SOLVER>.lagoon` in the case folder; again: appends the outputs
  written since. Fields are kept bit for bit, heights to float32 precision. On the
  FNPF and NHFLOW reference outputs: 5.0× and 5.6× smaller than the VTU/VTP files.
- CFD volumes (format 0.1, section 3a): Cartesian grids keep the heights of their
  levels once (`z`); MPI blocks may split the levels too (`start` i0, j0, k0).
  The converter, the app and the REEF3D writer handle them.
- LAGOON format 0.2: time series tables (wave gauges, 6DOF forces and motions, force
  files; one column per quantity, 64k-row chunks) and wave profiles (WSFLINE, one
  array per line). The converter writes them (again when a file changed; profiles
  appended); a case reads them from the store while the text files are unchanged.
- LAGOON format 0.2: floating bodies (section 9). The mesh of each 6DOF body is
  kept once and per output only its rigid motion (translation and quaternion),
  fitted to the written vertices and checked (to 4 float32 steps); a body that
  does not move rigidly keeps its vertices per output. On the NHFLOW ship run
  (75,696 vertices, 697 outputs): 1420× smaller than the VTP files, within 0.06 mm.
- Particles: CFD's CPM particles (`REEF3D_CFD_CPM_Particle`, a file per MPI rank)
  and NHFLOW's particles open as a *Particles* item, drawn as points coloured by
  a variable (velocity by default), with their own output times (TimeValue).
- The converter leaves out surfaces that are not on a grid (CFD's free surface is
  an iso-surface) and says so, instead of building a grid of holes from them.
- 4K films: from 2560 px wide the Mac's video hardware (VideoToolbox) encodes
  when it is there, else libx264 "veryfast"; frames go to ffmpeg as RGBA without a
  copy; the status bar reports frames per second, the encoder and where the time
  went.
- Vertical scale: the Sync button sits under the slider (the slider has the whole
  width); the slider goes where it is clicked, as the timeline. Playback up to
  240 fps (a precise timer, reading a quarter second ahead).
- Particle trails: *Trail [outputs]* on Particles and DEM elements draws the path
  of each particle (DEM: each element's centre) over that many outputs before,
  joined by its `id`, in the item's colour; from the store or the VTK files.
- LAGOON format 0.2: particles and objects (section 10). CPM and NHFLOW particles,
  DEM elements, ice floes, rod trees and mooring lines are particle sets: the
  points of every output one after another, cells stored again only when they
  change; the converter writes and appends them, the app reads them from the
  store. Mooring lines of the NHFLOW ship run: bit for bit, 5.2× smaller, an
  output read in 0.1 ms instead of 1 ms.
- The theme switch repainted every widget of the application, including those of
  closed windows Qt was deleting, which crashed the test suite now and then; it
  now repaints only its own window.
- ParaView reader plugin (`lagoon-format/paraview/lagoon_reader.py`): a store's
  outputs as structured grids per block, bodies as triangle meshes, particles as
  points (vertex cells) and objects as polygons or lines, with all their times.
- A case with a store opens it instead of the VTU/VTP output it was made from
  (unless the VTU/VTP output is newer); a store also opens on its own. Volume
  faces, vertical slices and probes read only the levels and tiles they need.

## 0.2.0.dev0 (phase 2, domain tools)

- Time series: REEF3D wave gauges (`REEF3D_*_WSF`), 6DOF forces, motions, velocities
  and mooring lines (`REEF3D_*_6DOF`) and force files are found in a case and read on
  first use (again when a running simulation appends to them). Units in column names
  and gauge positions are kept; REEF3D's `-1e20` and `nan` mean "no value".
- New item kind *Time series* (file and columns). Opening a case adds plots for the
  shown run's gauges, body forces and motion. A case with only time series opens too.
- Plot panel: one row per series, shared time axis, orange time cursor linked to the
  timeline and the 3D view; click or drag to set the time, wheel to zoom, right drag
  to pan, double-click to reset; legend with values at the cursor; min/max decimation.
- Slices through volume output (x, y or z plane), coloured by any variable, cut with
  marching tetrahedra in NumPy; vertical slices of σ-grids reuse their cut plan, so
  playing a slice costs only interpolation. *Add → Slice* cuts the middle of the volume.
- 2D from the front and the side: in 2D, *Top*, *Front* and *Side* (keys 7, 1, 3; Ctrl
  for the opposite side) turn the 2D view to that side; from the top everything is
  drawn flat as before, from the front or side it is an orthographic elevation of the
  shapes (with the vertical scale), still without rotation. *3D* leaves 2D. The side
  is saved with the session and filmed by the export (`lagoon-render --view 2d-front`).
- Probe time series: placing the orange dot on the free surface plots eta there over
  the whole run (at the nearest grid point; the coloured variable on other surfaces),
  as an orange "Probe" row in the plots, read in the background with a few bytes per
  frame. A box above the plots chooses what is shown: all plots, the probe, or one
  time series item.
- "Vertical exaggeration" is called "Vertical scale".
- Ice floes (`REEF3D_FNPF_ICE`, prisms of each floe) and rod trees (`REEF3D_RodTree`,
  corals or vegetation as rods with a radius, drawn as round tubes) are shown in 3D and
  move with the timeline, in ice and wood colour; their values per floe or rod (speed,
  contact force, colony, hydrodynamic force, ...) can colour them. Both write at their
  own interval: their times come from the files' `TimeValue`. The VTK reader reads
  line data and gives cell data to the points of each cell.
- DEM elements (`REEF3D_DEM_VTP`, one ASCII file per output with every element's
  triangles, velocity, id and whether it is resolved) are shown in 3D and move with the
  timeline; opening a case adds them, in rock colour. The DEM writes at its own
  interval (E 15): without a run log their times come from the files' `TimeValue`.
- Floating bodies (`REEF3D_*_6DOF_VTP`), mooring lines with their tension
  (`REEF3D_*_6DOF_Mooring`, legacy VTK) and porous or forced structures
  (`REEF3D_*_VRANS_VTP`, `_FORCING_VTP`) are shown in 3D and move with the timeline;
  opening a case adds those of the shown run. Bodies take a material colour.
- Click on a surface in the 3D view to read its values at that point; the marker
  stays (same size at any zoom, drawn on top) and its values follow the timeline. The
  values above the view start with the marker's orange dot.
- Viewport in the style of the REEF3D result animations ("studio"): white background,
  a fixed sun from above plus a headlamp, matt surfaces, plain sand bed, free surface in
  the new REEF3D colour map (blue troughs, white still water, orange crests), magnitudes
  in "ocean" (white to REEF3D blue). The dark blue look stays under View → Viewport look;
  `lagoon-render --style ocean` too.
- Mooring lines are coloured per vertex by tension, in the new "tension" colour map
  (REEF3D blue to red, without the white middle so lines read on white). The REEF3D
  colour map ends in a clear red-orange and a mid blue instead of near-black; the
  sun is lower, so waves show their shape.
- View → Theme switches at once (no restart) and takes the 3D view along: light with
  the studio look, dark with the ocean look.
- Full screen viewer (View → Full screen viewer, Cmd+Shift+F): only the 3D view and
  the player on the whole screen; Esc or "Exit full screen" brings the window back as
  it was.
- Automatic colour range: shown in the min/max boxes (read-only while automatic);
  found from frames spread over the run for surfaces (the first frame is often calm
  water); switching it off keeps the colours (the fixed range starts at the automatic
  one); switching it on finds it again.
- Reload (toolbar, File → Reload case, Cmd+R / F5): reads the case folders again,
  keeping items, time and camera; at the last frame it moves on to the new last
  frame. File → Follow running simulation reloads by itself when the output folders
  change (checked every 5 s, not while playing).
- LAGOON reads the run log when a case has one: every frame gets its simulation
  time from the log (no `P 30` needed; free surface and volume written at different
  intervals line up), files are assigned to the run that wrote them (a restart in
  the same folder is split by run, not guessed from file times), runs are labelled
  with their start, and the timeline steps through the logged output times. Cases
  without a log open as before. A small case written by the patched REEF3D (Stokes5
  tutorial with a restart) is a test case.
- REEF3D run log (`lagoon-format/RUN.md`, version 1): `REEF3D_Case/REEF3D_<SOLVER>_run.jsonl`
  states each run, the streams it writes (roles incl. floating bodies, DEM, CPM
  particles), and the time of every output; streams can register while running.
  Reference reader and checker: `python -m lagoon_format.run <case>`. The REEF3D
  writer (hans_dev patch, `runlog` class) was tested on the NHFLOW Stokes5
  tutorial with a restart; its log is a test fixture.
- Compare side by side (View → Compare side by side, Ctrl+Shift+2): two 3D views,
  each showing one case (chosen in its header); cameras move together and both
  follow the timeline. With two cases open, each view gets one.
- Wave profiles along lines (`REEF3D_*_WSFLINE`): new item kind *Wave profile*
  (lines, wave theory, profile in 3D). A *Wave profiles* tab next to the plots shows
  the elevation along x at the current time (FNPF's wave theory dashed) on a steady
  axis; the 3D view draws each line at its y, in the same colours. Files are timed
  by their `simtime`; a folder written by several runs shows the latest (unless it
  is a short start). Opening a case adds the profiles of the shown run.
- Wave gauges in 3D: each plotted gauge is a staff at its position with a dot at the
  water surface, in the colour of its plot line; the dot follows the timeline. Gauge
  files plot the first four gauges by default; *Gauges in 3D* turns them off.
- macOS: `setup_lagoon.command` builds `LAGOON.app` (`tools/make_macos_app.sh`), a thin
  bundle around the venv, so the menu bar and the Dock show LAGOON with its icon, and
  LAGOON can be started by double-click.
- Studio lighting is balanced for pygfx's physical lights, and the sun casts soft
  shadows (bodies on the water, land relief); the shadow map is fitted to what is
  shown. Crests of the REEF3D colour map end in a warm red.
- File → Export animation (Ctrl+Shift+E): films the 3D view as it is (camera, look)
  over a range of outputs into an MP4 (H.264, plays in QuickTime and PowerPoint), at
  a chosen size and frame rate, with the time and colour bars drawn in. Frames are
  rendered off screen while the next one is read. `lagoon-render case/ film.mp4
  --fps 25 --start 110 --end 400 --every 2` does the same without a window. Needs
  `imageio-ffmpeg` (now a dependency); without it numbered PNGs are written.
- Stronger 3D look: the sun stands across the wave crests (from -x, 31 degrees up),
  with more sun, less ambient light and less headlamp, and glossier water with a soft
  sun sheen. The "greys" colour map runs from dark to mid-light grey (no paper white).
- Bathymetry has a vertical exaggeration too, about the still water level (from the
  bed's still water depth), so bed and free surface can be exaggerated together.
- Colour maps are clamped at their ends: values at or above the top of the range
  wrapped round to the bottom colour before (dark spots on wave crests).
- A run that starts later on the timeline (outputs 0 to n overwritten by a restart)
  is hidden before its first output instead of showing its first frame frozen; the
  timeline (slider, first frame, playback loop) starts at the first output with data. The viewport header
  shows REEF3D's output number.
- Combo boxes in the property panel show their drop-down arrow again; spin boxes have
  clear up/down buttons and ignore the mouse wheel unless they have focus.
- Fixed: the renderer wrote into cached frames (pygfx buffers keep the array they are
  given), so changing the vertical exaggeration compounded, going back in time showed
  the last frame shown, and hidden dry land stuck to every frame. Buffers now get
  copies.
- Fixed: "frame all" and the shadow map use the shown data only; screenshots draw the
  view first, so they are never one change behind; gauges follow the case's
  visibility; a live theme switch recolours the viewport header; a bed from an
  earlier run shows at any time.
- New "rainbow" colour map (Tecplot's classic blue, cyan, green, yellow, red, with
  dark blue and dark red ends so the extremes keep a gradient) in place of cividis; "cividis",
  "jet" and "turbo" in older sessions and scripts map to it.
- Smoother playback: a playback clock that goes on as soon as the next frame is in
  (instead of a whole frame interval later), 4 reading threads prefetching 8 frames
  ahead, the shoreline's triangle list re-used while it stays put (no re-upload),
  gauges and scene bounds updated in place. The developer remote's `measure_play`
  reports where the time goes.
- Colour map and *Colour by* are independent again: choosing one never changes the
  other. Coloured by "none", a surface takes one colour of its colour map (sand: sand,
  greys: grey, white: white, others their middle colour), so a plain bed can still be
  recoloured; the range settings are greyed out. Bodies and structures take their
  material's colour.
- New colour map "white": grey (low) to white (high) when colouring by a variable, pure white
  when coloured by nothing.
- Regression suite for agreed behaviour: behaviour tests, text snapshots of the window
  (menus, toolbar, panels, properties of every kind) and reference images of the 3D
  view per platform; `pytest --update-snapshots` (`pixi run snapshots`) accepts an
  intended change. `lagoon-render --view 2d` renders the 2D view.
- Closing LAGOON in the full screen viewer keeps the panels for the next start.
- *Frame all* fits tall scenes (strong vertical exaggeration) in a wide window; they
  were cut off at the top and bottom. Flat scenes are framed as before.
- Playing with time series plots shown is fast again: the plots drew every line again at
  each frame (330 ms for the gauges of a long run, 3 fps); lines, grid and labels are now
  drawn once, and each frame draws only the cursor and the legend values.
- The timeline slider no longer jiggles while playing: the time label beside it took
  the width of each new text, so the slider changed width with every frame.
- Dragging the timeline slider while playing: playing goes on from where the slider
  is let go, at once. Frames the slider passed over are no longer all read one after
  the other (they queued up, and playing waited for them); a view asks only for the
  frame it shows now. Holding the slider pauses playing.
- The timeline slider goes where it is pressed and follows the mouse until let go,
  also while playing (pressed beside the handle, Qt's slider stepped towards the mouse
  again and again while playing moved it away: it jumped back and forth). Scrolling
  over the slider (two fingers on a trackpad) no longer moves the time.
- Opening a case shows its free surface in the properties panel (else its bed),
  not the last item added.
- Vertical exaggeration as a slider (log scale, 0.1 to 100, plus a number box) with a
  *Sync* button, on every item that has one and on the case. Sync on (the default):
  any of these sliders sets one value for the whole case, and free surface, bed,
  bodies and gauges all scale about the case's still water level. Sync off: each item
  has its own, starting from the case's value; one undo step either way.
- Bathymetry: *Hide wet land* leaves out the bed under still water, so only dry land
  shows (by the still water depth REEF3D writes with the bed).
- Rotation goes all the way round (pygfx stopped 1 degree short of the poles), always
  about the centre of the view. After the top view the scene no longer tips over when
  turned (the top view's "up" had become the orbit axis).
- Streamlines can also lie in their seed plane (*Lines in: seed plane*, the part of the
  flow across the plane left out, as on a slice) or on the free surface (its
  horizontal flow, from the free surface output, dry land left out). *Add →
  Streamlines* with a slice selected starts in its plane, with the free surface
  selected on the free surface.
- "Bathymetry" is called "Bed" (new items, menus, toolbar); sessions and scripts keep
  working.
- Streamlines through volume output (*Add → Streamlines*): lines along a vector field
  (the velocity) from seeds spread over a plane (x, y or z, through the middle at first),
  traced forwards and backwards until they leave the water, coloured by any variable
  (speed by default). REEF3D's volumes are columns (fixed levels for CFD, σ-levels for
  NHFLOW and FNPF), which makes finding points fast without a search tree; the volume
  of every MPI rank is joined first. Dry columns stop the lines. How the points form
  columns is worked out once per grid; later frames only pick their values, so
  playing with streamlines keeps up.
- Iso-surfaces of volume output (*Add → Iso-surface*): the surface where a variable has
  a value, e.g. REEF3D's level set `phi` at 0 (the free surface of a CFD run), a
  pressure or a speed; coloured by any variable, played like the rest. A new one
  starts on `phi` = 0 if the volume has it, else on the middle speed. Cut with
  marching tetrahedra like slices, with shared points merged and every triangle
  facing the rising field, so it shades smoothly (mixed windings shaded in stripes). At
  a time when the field does not reach the value, nothing is drawn.
- Vector arrows on the free surface and slices: *Vectors of* (e.g. the velocity), about
  how many arrows (spread evenly over the surface, also over the height of a vertical
  slice) and their length (1: the longest reach the next arrow; the scale stays put
  while playing). Vertical parts are exaggerated like the surface; in 2D the arrows
  lie flat on top. Filmed by the export too.
- Contour lines on the free surface, the bed and slices: *Contour lines of* (any
  variable, e.g. the bed's elevation or the surface's eta) and about how many lines.
  Levels are round numbers over the variable's automatic range and stay put while
  playing; the lines follow the surface as shown (exaggerated, or flat in 2D), dark on
  the studio look, light on the ocean look, and are filmed by the export too. Whole-
  number properties are edited without decimals.
- 2D view (button next to *Frame all*, key 2): everything drawn flat (the free surface
  as a plane coloured by its values over the bed, objects between, gauges and profiles
  on top; no shadows), seen from straight above, orthographic, no rotation; every drag
  pans, the wheel zooms. While it is on, 3D, front and side are greyed out. It is saved
  with the session and in scripts, both views follow it when comparing, and exported
  animations and `lagoon-render --view 2d` film it the same way.
- Studio look uses the ocean look's lights (headlamp, more sheen); the two looks now
  differ only in background. The sun is strong enough again for visible shadows.
- Ctrl+C in the terminal closes LAGOON properly (it used to close only the 3D view
  and leave the terminal waiting): the 3D view's library installed its own handler
  once its loop had started; LAGOON's is now put back.
- Move the view: Ctrl (or Cmd) + drag, Shift + drag or right drag; arrow keys move
  it by a tenth (Shift: a third).
- Fixed: the background loader could deadlock when a frame finished before its
  completion callback was registered (playing, prefetching).
- Faster animation export: frames are read several ahead in three threads and encoded
  while the next one is drawn (reading, drawing and encoding used to take turns), and
  H.264 uses the "fast" preset at the same quality setting. The log tells where the
  time went.
- Exported animations frame what the 3D view shows: the size has the view's shape
  (Full HD, HD or 4K wide); a 16:9 film of a differently shaped view showed more or
  less at the sides.
- Animations are saved next to the case by default (or in ~/Movies); an unwritable
  folder is reported before rendering starts.
- Developer remote: `{"diagnose": true}` reports the renderer's items, bounds, camera
  and sun.
- Dry land is left out of the free surface (where its `depth` is zero, as FNPF writes
  it), so the bed shows there; *Hide dry land* turns it off. A case shows its solver's
  bed even when the bed was written by an earlier run.
- Fresher look: light theme in REEF3D blues by default, dark theme under View → Theme
  (Fusion style on every platform), icons drawn in code, toolbar with icons and labels,
  larger player buttons, Space to play and pause.

## 0.1.0.dev0 (phase 1, viewer)

- REEF3D readers (`lagoonviz.core.data`), NumPy only: VTK XML `.vtu`/`.vtp` and the
  parallel `.pvtu`/`.pvtp`; raw appended, base64, zlib and ASCII data; arrays read on
  demand. Tolerates the oversized block header of REEF3D::FNPF's `elevation` array.
- MPI pieces are merged into one mesh (shared boundary points joined); volumes are
  reduced to their outer surface. Merge plans are made once per dataset.
- Case discovery: a case folder, a `REEF3D_*` output folder or a single file; free
  surface, bed and volume output of NHFLOW, FNPF and CFD; output interval from
  `ctrl.txt` (`P 30`). Folders holding several runs show the latest one.
- Frame cache (1 GB budget) and background loader with prefetch while playing.
- Scene: `Session.open_case`, `set_properties`, `fit_range`, saved camera; item kind
  `volume`; data-dependent choices (variables, datasets); colour maps as tables
  shared by all renderers.
- 3D viewport with pygfx (Metal, Vulkan, Direct3D 12): Blender-style navigation and
  view keys, colour bars, vertical exaggeration, automatic or fixed colour ranges.
- Timeline over the frames of the case, in seconds when the interval is known;
  play, step, scrub, playback speed. Scene tree groups items under their case.
- Headless rendering: `lagoon-render case/ out.png` and `render_session()`.
- Screenshots (View → Save screenshot, F12); `lagoon PATH` opens a case or session.

## 0.0.1.dev0 (phase 0, foundations)

- Repository layout: `lagoonviz` application (GPLv3) and `lagoon-format` (MIT).
- Qt-free core: scene with deterministic item ids, item kinds with validated properties,
  undoable commands, sessions saved as JSON, script recorder.
- Main window (PySide6): scene tree, viewport placeholder, properties panel generated
  from the item kinds, plots placeholder, timeline, Python console with command log;
  undo/redo, session open/save, script export, saved and resettable layout.
- Tests for core and GUI (offscreen), including the headless replay test.
- Layer rules checked with import-linter; CI on macOS, Linux and Windows.
