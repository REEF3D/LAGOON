# Cinematic looks and path tracing

For showcase pictures rather than for reading values.

## Cinematic looks

*View → Viewport look* has six cinematic looks besides Studio and Ocean:

=== "Sea"

    The open sea under a sky with clouds, in the 3D view itself: rippled water
    with the sky and the structures mirrored in it, out to the horizon. See
    [The Sea look](#the-sea-look).

    ![Sea](../images/look-sea.png)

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
gloss. Bodies in their default colour are painted hulls.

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
  It is carried along by the surface's velocity and fades in some seconds. *White water*
  (none, light, medium, heavy) of the free surface sets how much; no breaking in the
  results, no whitecaps in the picture.
- **Light on bodies, structures, stones and land:** wet and darker up to where the waves
  reach (sand and stone more than paint; a height from the waves' own, not a run-up from the
  results), light from the water on what faces down, darker corners, the haze of the air. The
  shadows are aimed at what you see from near, so a boat throws its shadow in a harbour a
  kilometre long.
- **Sky:** computed from the light the air scatters, so a low sun turns it and the light on
  the scene warm. *View → Sun and sky...* sets the weather (clear, fair, cloudy, rough, overcast,
  hazy): the clouds, how strong the sun and its shadows are, and what the water mirrors. The
  weather is a picture and changes nothing in the results; clouds stand still in a film.
  The *rough* sky has clouds with a body, marched through on the GPU: heaps lit by the sun
  over a dark base. They take some seconds to make and are kept for the next time.
- **Background ocean:** the sea goes on from the domain to the horizon, the waves at the
  domain's edge dying out in it. For a run with an irregular sea (B 92 31) it has waves of
  its own: the components REEF3D wrote to `REEF3D_Log-Wave`, added up at the time shown, out
  to five domain sizes. They are the undisturbed first order sea the run generates.
- **Whitecaps:** none by themselves. Short waves that break in the wind, drawn as the short
  waves are; 100 % covers 5 % of the sea, as in a wind of 16 m/s.
- **Weathered paint:** bodies painted in several colours get plates with joints, dirt, some
  rust, a deck with wet places, and glass that mirrors. What a part is made of follows from
  the name of its solid in the STL file (`window`, `deck`, `tyre`, `line`, ...).
- **Film camera:** off by itself. More contrast, bright light that glows, darker corners and
  a fine grain. For films; it changes colours, so not for reading values.
- **Grass on land:** off by itself. On, land above the beach is grass and not sand, while
  the bed has its default colours. The beach is as high over the still water as 5 % of the
  water's largest depth. The grass is drawn, not data: it says nothing of what grows there.

*View → Sea look...* turns the background ocean, the spray, the rotor wash, the grass, the weathered paint and
the film camera on or off, and sets how many whitecaps there are (0 to 200 %), how strong the **short waves** on the water are (0 to 200 %) and how high the **spray**
is thrown (0 to 500 %); the view follows at once. The spray's 100 % is what follows from the
results.
The settings are saved with the session and films use them too. In a script:

```python
session.set_sea_look(ocean=False, grass=True, ripples=0.5, whitecaps=1.0, lens=True)
```

What is REEF3D's and what is drawn: the surface's shape and its waves inside the domain
are the results. The *short waves* (*View → Sea look...*) are small waves below what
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
look...* turns the spray off and leaves the rotor.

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
