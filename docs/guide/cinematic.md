# Cinematic looks and path tracing

For showcase pictures rather than for reading values.

## Cinematic looks

*View → Viewport look* has eight cinematic looks besides Studio and Ocean:

=== "Sea"

    The open sea under a sky with clouds, in the 3D view itself: rippled water
    with the sky and the structures mirrored in it, out to the horizon. See
    [The Sea look](#the-sea-look).

    ![Sea](../images/look-sea.png)

=== "Harbour"

    A port or a coast in hazy, low sun: river water, land with trees beyond the
    domain, and, where you ask for them, ships with their cargo and quays with cranes. See
    [The Harbour look](#the-harbour-look).

    ![Harbour](../images/look-harbour.png)

=== "Wave basin"

    The run as a model in a hydraulics laboratory: clear turquoise water over a painted
    floor, a hall with windows and lamps mirrored in the waves. See
    [The Wave basin look](#the-wave-basin-look).

    ![Wave basin](../images/look-wave-basin.png)

=== "Open ocean"

    A sky with a low sun over the sea, reflected by the water.

    ![Open ocean](../images/look-open-ocean.png)

=== "Wave flume"

    A lab hall with rows of ceiling lights; neutral and bright.

    ![Wave flume](../images/look-wave-flume.png)

=== "Underwater"

    The camera below the surface: blue depth fog, light from above.

    ![Underwater](../images/look-underwater.png)

=== "Diorama"

    The model on a stand in ÆgirFrames' sky picture: the bed a solid block (light
    sand in the 3D view, dark rock path traced), the water see-through with blue sides down to the bed (path traced:
    a clear blue body of water).

    ![Diorama](../images/look-diorama.png)

=== "Diorama classic"

    The Diorama as it was: the model on a stand against a blue backdrop, in soft
    light, the bed a solid block of sand.

    ![Diorama classic](../images/look-diorama-classic.png)

They use physically based materials: smooth water that reflects its
surroundings, sand and rock with a fine grain, concrete, steel, offshore structure (painted
steel in offshore yellow, glossy), ice and wood (the
*Material* of bodies, structures and other objects). The surroundings are made by
LAGOON; nothing is downloaded. Water coloured by a variable keeps its colours;
coloured by nothing, it takes the look's water colour.

## The Sea look

*View → Viewport look → Sea* draws the water as the REEF3D::CORAL films show it, on
the graphics card and without Blender, in the 3D view, saved images and films. Water and
bed in their default colours are drawn as water and sand, without a colour bar. Choose a
variable, colour map, range or colour of your own and it is kept, the water's under a thin
gloss. CFD's free surface (`phi` at 0) is water too as the case opens, with the sea round its
domain; *Results on the water* shows the velocity on it. Bodies in their default colour are painted hulls.

- **Light on the water:** the sky mirrored in it, more the flatter the view, with the
  sun's glitter (*View → Sun and sky...* moves the sun and its glitter). Crests let light
  through in green-blue. From high above, where water mirrors little, slopes turned to the
  sun are lighter, more so in low waves: this shows the waves and does not measure them.
- **Mirror images** of bodies, structures and land over the water.
- **Under water:** the bed and hulls are seen through the water and fade with the
  length of the way through it. The free surface's *Opacity* below 1 makes the water clearer.
- **Spray** from the same places as the white water: off breaking crests, up walls, piles and
  stones the waves run into, and at a moving hull's bow. It rises as a white sheet with
  fingers, tears into drops, seen as streaks along their flight, and leaves mist; sun and sky
  light it, also through it from behind. Its height follows from the crest's
  height and the water's speed in the results, so gentle waves and slow model hulls throw
  next to none. Stones (DEM elements, a mole's rocks) and porous structures break the water up
  more easily than a smooth wall. Where outputs are far apart (0.5 s, say) a throw is shown
  slower than it is, so that it grows and falls over some pictures instead of flashing up in
  one; playing waits for it. The drops themselves are drawn, not computed: do not read a splash height
  or overtopping from them.
- **Helicopters** of a CORAL run (`heli_rotor` in `coral.txt`): the turning rotor, its blades
  smeared as in a film, and the jet made visible by the water it carries: spray that runs off
  over a wet deck, and spray blown up from the sea where the jet misses the deck. See
  [below](#a-helicopter-over-a-deck).
- **White water** where the results have it: at the crests REEF3D flags as breaking (in
  CFD, where the surface is steep, fast and churned), along the waterline of bodies, structures and
  stones that move past the water or are washed by it, and in the wake of a moving hull.
  It is carried along by the surface's velocity and fades in some seconds, and its pattern
  drifts with the water. Between two outputs a breaking crest is followed on its way; one
  that stands in a stream stays where it is. *White water* (none, light, medium, heavy) of the
  free surface sets how much (Properties; CFD's too), and *Foam* and *Foam lasts* in *View →
  Sea, Harbour and Wave basin looks...* set it in steps of a per cent: how much of the white is drawn (0 to
  200 %) and how long it stays after the crest broke (0 to 300 %; 0 %: only where the water
  breaks now). No breaking in the results, no whitecaps in the picture.
  On CFD's surface it is laid on from above, from ahead and from the side, by how the surface
  stands, so that a steep front has the same foam as the water behind it; with *Background ocean*
  the bed of the domain goes over into the dark of the sea instead of ending at its sides.
- **White water in rapids:** REEF3D flags waves that break on their way, not the standing waves
  and hydraulic jumps of a fast river. There it is estimated from the surface flow: where water
  runs together, shears, runs uphill or is supercritical, near water about as fast as its own
  waves. Seas, tides and quiet rivers have none by it. An estimate for the eye, made with NHFLOW
  and compared with photographs of the canoe course at Hohenlimburg: do not read air content or
  dissipation from it. CFD has its own criterion (above).
- **The shore:** the water lies level up to the ground and into it, instead of ending in the
  steps of the grid. Where it has been the sand is dark and shines, dries in patches over some
  two minutes, and a wall is wet up to the last high water: *Wet shore*, on by itself, read from
  the outputs. How fast it dries is drawn.
- **Rollers on breaking crests:** where REEF3D says a crest breaks, white water tumbles down its
  front and leans the way it goes, with lace behind it; the light comes through the crest before
  it breaks. One that stands in a stream (a hydraulic jump) is white all over and goes no way. On
  by itself. The heap is drawn, up to a quarter of the waves' height on top of the surface of the
  results: measure waves without it (*Rollers on breaking crests* off, or any other look).
  Between outputs it goes along with the crest: play or film with
  [smooth water](films.md), or the waves step from output to output.
- **Curved between the grid's points:** where cells are large for the waves (more than a tenth of
  their height), the water between the points is drawn curved as its slopes at them say, not as flat
  triangles, so a steep front goes on evenly also on a coarse grid. At the points it is where the
  results have it. In grids of very many triangles there is less of it. CFD's surface is drawn as it is.
- **Overturning crests:** none by themselves; *Overturning crests* in *View → Sea and Harbour
  look...*, for NHFLOW, FNPF and SFLOW. These have one height of the water at a place, so a wave
  that breaks is a steep front. Where the results flag it as breaking, it is steep (from a slope
  of 0.2 on, whole from 0.32) and high (from a good quarter of the run's waves, whole from half),
  water leaves its top a little faster than the wave goes, falls ahead of it as a stone would,
  tears and comes down in white water; the front under it is hollowed. Where, when, how high and
  which way follow from the results, how the sheet tears is noise. Drawn, not computed: read no
  heights, loads or air pockets from a picture that has them. Short pauses of the flag do not tear
  the sheet, and its white water stays a moment where it came down. Cells larger than a quarter of
  the waves' height draw a front out; its slope is taken as so much steeper. Play and film with [smooth water](films.md). CFD's surface folds over by itself and has none,
  nor has water that shows a variable in its full colours.
- **Light on bodies, structures, stones and land:** wet and darker up to where the waves
  reach (sand and stone more than paint; a height from the waves' own, not a run-up from the
  results), light from the water on what faces down, darker corners, the haze of the air. The
  shadows are aimed at what you see from near, so a boat throws its shadow in a harbour a
  kilometre long. Mountains shade the land and the water behind them as far as the sun is low.
- **High sun:** the view stops down for it as a camera does, so white decks, sand and grass
  keep their shape at noon. The sea keeps its colour; in the Harbour look the ripples draw a net
  of light on a shallow bed. The same holds for the other natural looks. A body with a
  colour of its own is painted in it (white boats are white, not mirrors of the sky). Light from
  straight above is flat all the same, there are no shadows to show the shapes: 20 - 45° suits
  most scenes. At 54° north (Kiel) the sun is never higher than 59°, at 63° north (Trondheim) 50°;
  *Time of day* keeps to that.
- **Sky:** computed from the light the air scatters, so a low sun turns it and the light on
  the scene warm. *View → Sun and sky...* sets the weather (clear, fair, cloudy, rough, overcast,
  hazy, storm, or the hours after sunset, see [Evening and night](#evening-and-night)): the clouds,
  how strong the sun and its shadows are, and what the water mirrors. The weather is a picture
  and changes nothing in the results. Clouds stand still, unless *Moving clouds (films)* is on:
  then they go over the sky at 10 m/s with the run's time (some seconds more per picture).
  They stand in space, with sides in the light and grey bases, and throw their shadows on land
  and sea where the sky has them (*Cloud shadows*, on by itself). Water coloured by a variable
  at 100 % keeps its colours: no shadow of a cloud or a mountain lies on them.
  The *rough* sky has clouds with a body, marched through on the GPU: heaps lit by the sun
  over a dark base. They take some seconds to make, are kept for the next time, stand still
  in films and throw no shadows on the sea.
- **Camera look:** on by itself. A little more contrast, a crisp picture, and bright light that
  glows, as a camera has it. Not while an item is coloured by its values,
  nor with *Film camera*, which has all of that itself.
- **Background ocean:** the sea goes on from the domain to the horizon, the waves at the
  domain's edge dying out in it. For a run with an irregular sea (B 92 31) it has waves of
  its own: the components REEF3D wrote to `REEF3D_Log-Wave`, added up at the time shown, out
  to five domain sizes. They are the undisturbed first order sea the run generates.
- **Whitecaps:** none by themselves. Short waves that break in the wind, drawn as the short
  waves are; 100 % covers 5 % of the sea, as in a wind of 16 m/s.
- **Wind waves:** none by themselves. *Wind waves* in *View → Sea, Harbour and Wave basin looks...* puts
  waves of the wind on the water that are too short for the run's grid, with real heights: up to
  300 cm significant height, each some 20 times as long as high (1 m: 22 m). They ride on the
  waves of the results, are lower where those are low, as behind a breakwater (a tenth of them
  stays), and die out in water too shallow for them. Drawn, not computed: the run
  does not know of them, so read no heights, loads or overtopping from a picture that has them.
  Water that shows a variable in its full colours has none.
- **Weathered paint:** bodies painted in several colours get plates with joints, dirt, some
  rust, a deck with wet places, and glass that mirrors. What a part is made of follows from
  the name of its solid in the STL file (`window`, `deck`, `tyre`, `line`, ...).
- **Film camera:** off by itself. More contrast, bright light that glows, darker corners and
  a fine grain. For films; it changes colours, so not for reading values.
- **Land beyond the domain:** off by itself. On, a coast goes on beyond the domain with grass,
  trees and houses instead of open sea, see [The Harbour look](#the-harbour-look).
- **Grass on land:** off by itself. On, land above the beach is grass and not sand, while
  the bed has its default colours. The beach is as high over the still water as 5 % of the
  water's largest depth. The grass is drawn, not data: it says nothing of what grows there.

- **Loose stones on steep banks:** off by itself. On, blocks lie on the steep banks of rivers
  and shores that the grid shows as smooth slopes (steeper than about 20°, cells up to 6 m), as
  large as the height of the bank says, away from structures and quays. Drawn, not surveyed: the
  water does not feel them, and the bed is where the run has it.

*View → Sea, Harbour and Wave basin looks...* turns the background ocean, the spray, the rotor wash, the weathered paint, the
film camera, the surroundings and what else is described below on or off, and sets how many whitecaps there are (0 to
200 %), how much **foam** and how long it lasts, how strong the **short waves** on the water are (0 to 200 %) and how high the **spray**
is thrown (0 to 500 %); the view follows at once. The spray's 100 % is what follows from the
results.
The settings are saved with the session and films use them too. In a script:

```python
session.set_sea_look(ocean=False, grass=True, ripples=0.5, whitecaps=1.0, lens=True)
session.set_sea_look(rapids=False, rubble=True)   # no estimated white water; stones on banks
session.set_sea_look(foam=0.5, foam_life=0.3)      # half the foam, soon gone
session.set_sea_look(lips=True)                    # steep breaking crests overturn
session.set_sea_look(wind_waves=1.2)               # short waves of the wind, 1.2 m high
```

What is REEF3D's and what is drawn: the surface's shape and its waves inside the domain
are the results. The *short waves* (*View → Sea, Harbour and Wave basin looks...*) are small waves below what
the grid resolves; they only tilt the light and leave the heights as they are. The sea
around the domain is drawn too. Both follow the time of the data, so a film comes out
the same every time. With outputs far apart the ripples run slower than they would in
nature, so they do not jump from frame to frame, and so does the spray;
[smooth playing](timeline.md#smooth-playing) and smooth films show both at their true speed.

The first picture with white water takes a few seconds in a large case (the outputs before
it are read); the view shows the water without it until then. Bubbles are in
path tracing only.
Path traced, the Sea look is a coast under the same sky, without these settings.

### Bodies in their own colours

The bodies of a CORAL run show the surfaces that `shape <body> stl <file>` gives them. An
ASCII STL is a list of solids; one with a colour in its name is painted with it:

```
solid windows #16222a
```

Solids without one are light grey. Edges stay sharp and round parts round. A hull that the
solver moves (`fluid_body`) and that has such a surface is drawn as that surface, not as the
closed hull inside it that the solver computes with. A solid colour, another material or a
variable chosen for *Bodies* goes before the parts' own colours. The colours need the store
(P 18) and the case's `coral.txt` and STL files beside it.

### A helicopter over a deck

With `heli_rotor` in `coral.txt` and its output in `REEF3D_CORAL`, LAGOON draws the rotor
where the body has its hub, in every 3D look, and in the Sea look its wash. What is CORAL's
and what is drawn:

- from the run: where rotor and deck are and how they lean, the speed of the jet along the
  deck (`<rotor>_outwash`), the part of it that meets the deck (`<rotor>_on_deck`), the
  wind (`wind steady`);
- drawn: each streak and puff of the spray, how much of it there is (by the square of the
  jet's speed) and how high it rises. Do not read a spray height or visibility from it.

Rotors are not drawn with a vertical exaggeration or in 2D. *Rotor wash* in *View → Sea
and Harbour look...* turns the spray off and leaves the rotor.

## The Harbour look

*View → Viewport look → Harbour* is the Sea look in the light of the Hamburg film
(REEF3D::CORAL validation 70, the passing container ship): a low sun in haze, grey-green
water full of silt with long, broken mirror images, and the soft tones of a film. White
water, spray, sun and sky work as in the Sea look. It also draws surroundings:

- **Land beyond the domain:** where the bed is land at the domain's edge, it goes on, with a
  winding shore and low hills. Not around domains smaller than 250 m, such as flumes.
- **Trees** and **houses**, each switched by itself, on that land and on the land in the domain,
  away from structures, bodies and quays. The trees are single ones with trunk, limbs and leaves:
  broadleaf trees and birches at a flat coast, spruces, birches and pines with mountains. Those
  near the camera are drawn in full, those farther off simpler, and only where the camera looks;
  coming nearer, one fades into the other. *Wind in the trees* lets them sway with the run's time,
  in films and while it plays: a light breeze that is drawn, not the run's wind.
  They are made up, not surveyed. If a computer turns the view slowly, switch *Trees* off first.
- **Ships:** *Bodies drawn as* in the window below (or in a body's Properties) gives every long
  hull among the bodies paint, a deck, a deckhouse and cargo: *container ship*, *tanker* or
  *bulk carrier*. Found are hulls of 45 m and more that float; buoys, caissons and small boats
  stay as they are. She moves exactly as REEF3D computed. *As computed*, the default, shows the
  body itself. See also [Yachts, wind turbines and fish cages](#yachts-wind-turbines-and-fish-cages).
- **Quays:** *Draw a quay...*, then click its edge in the 2D view and the last point again to
  end. A container terminal with cranes and stacks stands on the land behind it, as high as
  the bed there and as deep as set beside the button.
- **Film tones:** softer colours, deeper shadows, a little grain. They stay off while anything
  is coloured by values, so those colours are those of the colour bar. Mooring lines and
  structures in their default colours are drawn as ropes and in their material here.

*View → Sea, Harbour and Wave basin looks...* switches each on or off, in the Sea look too: there a tick at
*Land beyond the domain* is enough for a coast: grass, trees and houses come with it. Each of the
two looks keeps its own land, grass, trees, houses, mountains, skerries, film tones and ship waves; the rest holds for
both. The first time, land and ships appear a moment after the picture. In a script:

```python
session.set_property("body-1", "ship", "container ship")
session.add_quay((-518, 0), (518, 0), deep=320)   # its edge; the water side is found
session.set_sea_look(houses=False, look="harbour")   # trees stay; without look: in both
write_movie(session, "harbour.mp4", times, style="harbour", smooth=True)
```

!!! warning "Drawn, not computed"

    The land beyond the domain with its mountains and skerries, trees, houses, cargo, deckhouses, cranes and terminals are
    drawings, and so are ship waves, lamps, yachts' rigs, wind turbines and fish cages. REEF3D
    does not know of them: no wind shelter, no loads, no mass. Say so where you show such a
    picture.

Both looks can also show the results, more of the surroundings and other hours of the day:

### Results on the realistic water

In *View → Sea, Harbour and Wave basin looks...*, group *Results*:

- **Colours of the results** (0 to 100 %): the free surface's variable, its elevation by
  default, as a tint on the water, which keeps its mirror images and waves. At 30 to 50 % a
  drawdown or a surge shows and the picture stays a picture; 100 % is the colour map in full.
  Range and colour map are those of the item, and its colour bar appears.
- **Contour lines of the results:** thin lines at round values of that variable, with or
  without the tint. They follow the pixels, so they stay sharp from near.
- **Mooring lines coloured by tension** instead of drawn as ropes.
- **Forces on floating bodies:** an arrow over each body with the water's horizontal force on
  it and its size. It is read from the run: `REEF3D_6DOF_forces_*.dat`, or CORAL's `flow_*`
  columns. Each body has its own scale, its largest force of the run being the longest arrow,
  so compare the numbers and not the lengths of two bodies.

```python
session.set_sea_look(results=0.45, lines=True, loads=True, forces=True)
```

### Evening and night

*Time of day* in *View → Sun and sky...* puts the sun where it is at an hour of a day, and the
sky, the light and the lamps of the Sea and Harbour looks follow: a low warm sun, dusk, the blue
hour, night with a full moon across from the sun, dawn. The hours are **solar time**: at 12:00
the sun is in the south. A case with a [georeference](maps.md) knows its latitude and where north
is; without one it lies at 60° N with north towards +y. In films and while playing the clock
*stands still*, *goes on until* another hour that it reaches at the end of the run (a time lapse),
or goes *as fast as the run*, for a storm surge over days. The other looks take the direction of
the light from it, too. In a script:

```python
session.set_time_of_day(17.5, date=(3, 20))              # half past five, on 20 March
session.set_time_of_day(4, date=(6, 1), until=22)        # a film through the day
session.set_time_of_day(0, date=(8, 7), real=True)       # with the run's own seconds
```

Without a clock there are two more skies: in the *evening* the sun has just set where the
slider has it, its glow over the horizon; at *night* the moon stands in the sun's place. Lamps
are lit then: on the terminals' masts and cranes, in streets, on ships (with their side lights,
red to port and green to starboard) and in windows, with long streaks of light on the water.
Lamps on a terminal light the ground, stacks and hulls near them; the others only shine.
In a script: `session.set_sky("evening")`.

### Ship waves

A coarse grid has the long waves round a ship, the drawdown and the surge, but not the short
ones that follow her: at 8 knots they are 11 m long. *Ship waves* (on by itself in the Harbour
look) draws those from linear theory: from her lines, her draught, her speed in the results
and the depth, for the two longest ships under way. Waves longer than about 14 cells are the
results' and are left out, so with a fine grid nothing is added. They only tilt the light: the
surface keeps its heights, and no plot or force changes. A straight course is assumed, quays
do not throw them back, and for slow ships they are made smaller than theory has them, as
real ones are.

### Yachts, wind turbines and fish cages

*Bodies drawn as* (or *Drawn as* in a body's Properties) also has:

- **Sailing yachts:** every small hull (4 to 45 m) becomes a yacht as long and wide as she is;
  with a mast if the run's geometry has one on her, else a motor boat. The 40 nearest to the
  camera are drawn in full, with cockpit, rigging, rails and fenders. An item with the same
  boats as they lay at the start (such as *Boats (static)* of a marina) is left out while they
  are drawn.
- **Wind turbines:** one stands on every pile or floater that comes out of the water, on the
  middle column of several. The rotor follows from the size of the pile or floater (240 m for
  a pile of 10 m), its tips go at 80 m/s and it faces -x. The body itself stays visible.
  Structures have this choice too, for monopiles.
- **Fish cages:** every floating ring becomes a collar of two pipes with its rail, bird net and
  buoys. Nets and mooring lines are drawn as the run has them.

### Mountains

The coast that is made up beyond the domain is a flat one, as in the Netherlands or northern
Germany. *Mountains* in the group *Surroundings* gives it a height, 0 to 1500 m, and it becomes
one as in Norway: ridges and valleys behind a narrow strip at the shore, bays and fjords, rock
where it is steep, spruce up to the tree line, heather above it and snow on tops over about
700 m, with wooden houses near the water. They go on for 15 km, each ridge paler than the one
before. 300 to 500 m look like the south coast, 1000 m and more like the fjords and the north.

They stand where the domain's edge is land; an open sea stays open. The run's own bed and the
ground of a terminal are not changed. Each of the two looks keeps its own height. With
*Surroundings from maps* the land has its real heights instead, and gets rock, spruce and
snow where these are over 300 m.

```python
session.set_sea_look(mountains=1000)
```

### Skerries

*Skerries* puts low rocky islands in front of the coast, the skjærgård: bare rock with heath and a
few pines, some cabins, and a lighthouse that is lit in the evening. They go with mountains and with
a flat coast. They keep clear of the domain and leave a wide lane open straight out to sea, so the
run's waves stay in view. They are drawn only: no wave breaks on them or is sheltered by them. Foam
lies where the sea beyond the domain meets rock. They need land at the domain's edge and the
background ocean, and with *Surroundings from maps* there are only the real islands.

```python
session.set_sea_look(mountains=900, skerries=True)
```

### Surroundings from maps

*Surroundings from maps* replaces the made-up land by the real one, for a case with a
[georeference](maps.md): water, woods, roads and buildings from OpenStreetMap (buildings and
roads up to 2.5 km from the domain), the ground's heights from the Copernicus model GLO-30.
Buildings are blocks as high as the map says, or as is usual for their kind. The domain keeps
the run's own bed.

The data are downloaded once, which takes some seconds to a minute, and then kept in LAGOON's
cache; films use what is there. The window says what came. Where a service cannot be reached,
what it lacks is made up as before. Both ask to be named: LAGOON writes the names under the
view and into the corner of films and saved images.

```python
session.set_georef("EPSG:25832", origin=(558223, 5932221), rotation_deg=0.35)
session.set_sea_look(real=True)
```

Path traced, the Harbour look is the Sea look's coast, without the surroundings.

### Weather and seasons

*View → Sea, Harbour and Wave basin looks...*, group *Weather and season*; all of it is drawn and none of it
is in the run:

- The **sky Storm** (*View → Sun and sky...*) has low, dark, torn clouds, and brings rain and
  mist by itself. On the water it puts streaks of foam along the wind and short crests that
  break. These whitecaps are **not** the results: REEF3D's own breaking is the white water that
  is there under any other sky too.
- **Rain** (0 to 200 %) in the air, its rings on the water near the camera, wet ground with
  puddles on quays and roads.
- **Mist** (0 to 100 %): how short one sees, from 9 km down to 180 m.
- **Season:** in *autumn* birches and broadleaf trees turn yellow and red, each its own way, and
  the grass dries. In *winter* they are bare, snow lies on spruces, land, roofs and quays where
  the waves do not come, and rain falls as snow.

```python
session.set_sky("storm")
session.set_sea_look(rain=1.0, mist=0.3, season="winter")
```

### Floods, people and cars

Group *Flood, people and cars*, all off by themselves:

- **Buildings of the run as houses:** blocks that stand up from the land in the bed, as a town is
  put into a flood model, get walls with windows and doors, and roofs. Lamps are lit in some rooms
  after sunset. The walls stand where the bed's walls come down to the ground and are as high as
  they are, so the water stands at them as in the run; windows, doors and roofs are drawn. LAGOON
  takes for a building what goes down steeply on (nearly) all sides, is about level on top or as
  high over the land everywhere, 2.6 to 90 m wide and on land. Quays, cliffs, rocks, hills, walls
  and piers stay as they are. Terraced houses of different heights are houses of their own.
  REEF3D writes the bed as the mean of the cells round each point, which draws a wall out over
  two or three points; the drawn wall stands where it is half way up. On a coarse grid houses a
  cell apart become one: of the 60 houses of the Merewether flood (Newcastle, Australia, 2007)
  45 are drawn with cells of 2 m, 56 from its terrain with 1 m.

  Houses that are **solids** and not part of the bed, as in NHFLOW and CFD runs with an STL or
  with boxes from ctrl.txt, are drawn the same way: upright blocks with a level top that stand on
  the land. Solids cut out of the grid's cells have outlines in steps; the drawn walls run
  straight through these and enclose the same area, so they stand up to about a cell off the
  solid. Wings get roofs of their own. Often such solids are columns through the whole domain,
  whose height says nothing (in the Merewether case with NHFLOW they all end at 70 m): these get
  one or two floors by the size of their footprint, which is **made up**. A height the run does
  give is kept. Round tanks, piles, walls, piers, decks, rubble and solids in the colours of a
  result stay as they were computed.
- **Streets between them** (with the buildings, on by itself): carriageways with kerbs, manholes
  and patches, paving along the walls, front gardens at small houses, paved courtyards, and street
  lamps that light the road after sunset. A street lies half way between two blocks that are 8 to
  50 m apart, on land that is neither steep nor under the still water. Cars park at the kerb, trees
  keep off, puddles stand on it in the rain and it is ploughed in winter. The streets are drawn on
  the bed: they are not in the run, which has its own heights and roughness. A bed in the colours
  of a result has none.
- **Muddy water** (0 to 100 %): brown, and one hardly sees into it. Where it has been it leaves
  silt on the ground and a line on walls at the highest water so far, both from the results.
- **Flotsam** (not in films that run much faster than nature)**:** planks, branches, crates and barrels lie about on ground that is flooded later,
  are picked up when the water comes, and drift with the **velocity of the run**. They are
  drawn: they do not act on the water, on each other or on buildings.
- **People** (1.75 m) stand and walk on beaches, quays and in streets, and **parked cars** stand
  along buildings of the run and by drawn houses. They show how large things are. Only where the
  run stays dry from its start to its end; nobody on roofs. Where heights are drawn exaggerated
  they stand at the same places on the drawn ground, as tall as ever. They are no simulation of
  an evacuation.
- **Water depth in colours up to** (group *Results*): the water in the colours of its depth over
  the bed, with a colour bar.

They need the water's velocity in the results, as the foam does. The first picture reads up to 240
outputs of the run.

```python
session.set_sea_look(buildings=True, mud=0.7, debris=1.0, people=1.0, cars=1.0)
session.set_sea_look(streets=False)       # the buildings alone
session.set_sea_look(depths=2.0)          # colours from 0 to 2 m
```

## The Wave basin look

*View → Viewport look → Wave basin*: the run as a model that stands in a hydraulics laboratory,
for model tests, flumes and all that is to look like one. As in a film, in the 3D view itself:

- **Water:** clear and turquoise. The floor is seen where the bent light comes from, so its lines
  move with the waves; the longer the way through the water, the bluer. No ripples are drawn on
  it by themselves: what moves is the computed surface (*Short waves* adds some).
- **Mirror images:** the hall's windows and lamps, at the place where they are, bent by the
  computed waves; and the bodies and structures. *Soft light* spreads the light of the lamps and
  windows, as a cloth under them does: at 0 % the water shows each lamp, at 60 % soft bands, at
  100 % an even shine.
- **Floor:** the bed in its default colours is painted, with a line at each unit of length; what
  slopes or lies dry is grey mortar. *Net of light on the floor*: the waves gather the light under
  their crests and spread it under their troughs, from the curvature of the computed surface.
- **Hall:** the basin's walls, the floor round it, walls, windows, ceiling, beams and lamps. Seen
  from outside, the walls on your side and the ceiling are left out, so that one can look in.
  Where the bed is higher than the hall's floor, the wall goes up with it.
- **Wave maker, railing and cabinets:** the boards of a wave maker where the run makes waves (at
  its lowest x, where the water is deep enough), a railing, a desk, cabinets. The run's **wave
  gauges** stand on the floor, their heads in the colours of the plots, when their item is ticked.
- **Bodies** in their default colour and material are painted yellow with a light deck on level
  tops, structures without a material of their own light grey, mooring lines are chains.

The hall is as large as the domain asks for: 1 to 1 for domains of 5 to 45 m, larger and smaller
in proportion for others. A harbour of 900 m is then a model of it in a basin 45 m long; its lines
on the floor are 20 m apart. The floor round the basin stands above the run's waves.

*View → Sea, Harbour and Wave basin looks...* has the options that mean something here, and *Hall
around the basin*, *Wave maker, railing and cabinets*, *Net of light on the floor* and *Soft light*. There is no
weather, no land and no time of day, and the light is that of the hall, whatever sun and sky the
session has. The look keeps *Short waves*, *Weathered paint* and *Film tones* for itself. In a
script:

```python
session.set_sea_look(fittings=False, look="wave_basin")   # the basin and the hall alone
session.set_sea_look(soft_light=0.6, look="wave_basin")   # no lamps to be seen on the water
write_movie(session, "basin.mp4", times, style="wave_basin", smooth=True)
```

While the view is turned or the run plays, the 3D view measures how long the graphics card takes for
a picture in this look. Where it cannot keep up, it is drawn with fewer pixels (three quarters or half
of them a side) until nothing moves any more. Images and films are always drawn in full.

!!! warning "Drawn, not computed"

    The hall, the wave maker, the stands of the gauges and the colours are drawings. The boards do
    not move, and the walls drawn at the domain's sides are not walls of the run: what its sides
    do to the waves is as its control file says.

Water and mirror images are made from what the camera sees and what it would see from under the
water: what is hidden there behind a body is filled in with the floor beside it. Path traced, the look lights the domain with the hall's light,
without the hall.

## Path tracing with Blender

[Blender](https://www.blender.org)'s Cycles path tracer renders the same scene with
light that bounces: reflections and refraction through the water, soft shadows,
light through the surface onto the bed. LAGOON runs Blender in the background as
a separate program; Blender's window never opens.

Clear water (a free surface coloured by nothing) goes to Blender as a body of
water: the surface, walls along the sides of the domain and the shore, and a
floor. A CFD run's free surface (the iso-surface of the level set `phi`) coloured
by nothing goes as its water as it is: the part of the volume where `phi` is 0 or
more, closed by the faces of the domain under water, so a jet over a weir or a
breaking wave keeps its shape (no walls or floor are added). Above water it is rendered as [ÆgirFrames](https://github.com/NTNU-MCS/aegir-frames)
renders the ocean: glass in the look's water colour that refracts and reflects
what the camera sees, while light, shadows and reflections pass through it, so the
bed and the structures under it are lit as in air and cast their shadows on the
bed; a faint haze fills it. It is subdivided when rendered, for smooth crests
(twice, unless its mesh is already as fine as the picture's pixels). In the Open
ocean look it carries small wind ripples that break the reflections into
glitter. Under water the water absorbs light the deeper it goes and scatters
it. Water coloured by a variable stays an opaque, coloured surface, so its colours
read. Where the water thins out to nothing at the shore it fades away, so the sand
shows instead of a sheet of glass.

The **Open ocean**, **Wave flume** and **Diorama** looks are path traced as
ÆgirFrames shows a case: the domain as a model floating in ÆgirFrames' sky
picture, a panorama of a clear sky over the sea with a low sun, which lights the
model and is seen behind it. The picture is turned so that its sun stands in the
sun's direction (*View → Sun and sky...*); its sun's height is the picture's own, about
30°. A bed in its default colour is ÆgirFrames' dark rock in the Wave flume and
Diorama looks, and structures and bodies in their default colours are
ÆgirFrames' red (half metallic, matte); colours you choose are kept.
The 3D view shows these three looks with the same sky picture and red, with the
bed in LAGOON's light sand (the water stays a surface there, not a body of glass).

In the **Open ocean** look a coast looks like one: the bed (coloured by nothing)
is dressed by its height above the still water level and its slope, with sand
under water, wet sand at the water line, dry sand, grass and heath higher up, and
rock where it is steep. At the sides of the domain the land is cut off in rock
down to a base, and the water ends in clear walls, with small wind ripples on it
and broken foam just off the beach.

1. Install Blender 4.2 or newer. LAGOON finds it in Applications (macOS), on the
   `PATH`, or where the environment variable `LAGOON_BLENDER` points.
2. Choose a cinematic look (with Studio or Ocean, Cycles uses Wave flume or Open
   ocean).
3. *File → Export image… → Renderer: Blender Cycles* for one picture of the 3D view
   as it is, or *File → Export animation… → Renderer: Blender Cycles* for a film:
   the same scene, samples and white water, so a still looks like the film's frame.

```bash
lagoon-render flume.lagoon-session still.png --engine cycles --style open_ocean
lagoon-render flume.lagoon-session film.mp4 --engine cycles --samples 64 --size 1920x1080
```

### Foam, spray and bubbles

Path traced films and stills show white water where the free surface breaks:
spray thrown off the crests, foam drifting on the surface and fading, bubbles
under it rising to the top. It is born where REEF3D flags breaking (NHFLOW's
`breaking`), on sharp crests whose water runs forward fast, and where the
surface flow converges and traps air near a breaking crest (CFD's surface, rough
from cell to cell as it is cut from the volume, is smoothed over a cell or two
first, so waves that do not break have none), and it moves with the free surface's
velocity from output to output. Its size and lifetime scale with the case (the
cells and the water depth), so a flume and a coast look alike. A still runs the
foam from a few wave periods before its time, so it has formed.

It needs the free surface's velocity (NHFLOW and FNPF write it on their grid; for
CFD it is read whatever the surface is coloured by) and the output times in
seconds; without them the export says why there is none. CFD's water shown as an
iso-volume of phi (from 0) gives it too, from its top. CFD's free surface (the level set `phi` at 0, cut
from the volume) and the *Free Surface AMR* are on no grid: they are put on one of
their cell size first (the highest point near each grid point, the top of an
overturning crest), the same for every output, and CFD's water depth comes from
its bed. A surface finer than 400 grid points along its longer side (CFD's fine
cells, a large grid) is put on a grid of 400 points: the particles are a fraction
of a grid cell, so they stay large enough to see. Once there are 400 000
particles, only as many are born as have gone. No white water is born in the last two cells along the domain's edges.
The warm-up before a still reads at most 24 outputs (every so many over a long
one): a surface cut from the volume takes a second or two each. How much there is: *View → White water in Cycles*
(*None*, *Light*, *Medium*, *Heavy*; Medium by default, Heavy as much as before
October 2026), also in the export dialog, or `--white-water light` on the command
line (`--no-foam`: none). In a script, `path_trace(..., foam="light")`.

### Time

Path tracing takes from seconds to minutes per frame, depending on the size, the
samples and the GPU. The progress dialog shows what Blender is doing (its first
run on a computer compiles its GPU code, which takes a few minutes once).

- **Samples** per pixel (default 64): the images are denoised, so 32 to 64 are
  usually enough; 16 for a quick look.
- **Size**: HD takes half the time of Full HD, 4K four times as long.
- Blender uses the GPU (Metal, OptiX, CUDA, HIP or oneAPI) when there is one;
  the first lines of its log say which.

A stopped film goes on where it stopped: the scene and frames are kept in
`<film>.cycles/` beside the film, and when the film is made again, frames whose
data, camera and settings have not changed are kept. Blender's own output is in
`<film>.cycles/blender.log`.
