# The 3D view

## Moving around

| | Mouse or trackpad | Blender style |
| --- | --- | --- |
| Turn | left drag | middle drag |
| Move | right drag | ++shift++ + middle drag |
| Zoom | wheel, two fingers or pinch | ++ctrl++ + middle drag |

The view turns, moves and zooms about the surface in the middle of it: as a turn,
a move or a zoom begins, the point it is about is put onto what the view shows
there (it used to stay at the middle of the whole model, often far beyond the
detail looked at: turning swung the detail away and zooming stopped short of it).
So zooming closes in on the middle of the view as far as wanted, without the
scene sliding sideways; to zoom onto a detail, move it to the middle first. It
turns all the way round. Keys (with the view in focus: click it first):

| Key | View |
| --- | --- |
| ++1++, ++3++, ++7++ | front (looking along the x axis), side (across it), top (with ++ctrl++: back, other side, bottom) |
| ++5++ | perspective or orthographic |
| ++n++ | north up |
| ++p++ | Probe: a click lists every value at a point (++escape++ ends it) |
| ++2++ | the 2D view (see below) |
| ++home++ or ++period++ | frame everything |
| arrow keys | move the view (with ++shift++: further) |
| ++cmd++ / ++ctrl++ + left, right | one output back, forth (as in the rest of the window) |
| ++space++ | play or pause |

![The flume from the side, in perspective](../images/view-studio.png)

## The 2D view

++2++ switches to a flat, orthographic view without rotation, where any drag
moves the view. In it, ++1++, ++3++ and ++7++ choose the side it looks from: from
the top every item is drawn flat (the free surface as a plane coloured by its
values, over the bed) but lit as in the 3D view, in the same look and light, so
waves and the bed's relief stay shaded; from the front or side it is an elevation
of the shapes.
++2++ again goes back to 3D. The buttons in the corner of the view do the same.

From the top the view shows the model's axes (x to the right, y up), also for a
model turned on the map. *North up* in the view's bar (++n++) turns the view so
that north points up the screen, in 2D and in 3D (the tilt kept): north of the
case's georeference ([Maps](maps.md)), else the model's y. The slider and the
degree box next to *Probe* turn the view gradually about the vertical through the
middle of the view, in 2D and in 3D, the tilt and the zoom kept: the degrees say
where it looks, from the model's y towards its x (from the top 0° is the model's y
up the screen, 90° its x up), in steps of 1°. They follow the view when you turn it
with the mouse.
A *Background map* under the case follows the 2D view, fetched
again in finer detail when you zoom in and for the new area when you pan; a bar
above the view counts its tiles while they come.

![The 2D view from the top](../images/view-top.png)

## Looks

*View → Viewport look* sets how the 3D view is drawn. The menu has three sections:
LAGOON's plain looks (Studio, Ocean), its natural water (Sea, Harbour, Wave basin), and the looks
that show what Blender renders.

- **Studio** (light grey, the default) and **Ocean** (dark blue): plain, even
  lighting for reading values.
- **Sea**: the open sea of the REEF3D::CORAL films, out to the horizon: rippled water
  with the sky and the structures mirrored in it. See
  [The Sea look](cinematic.md#the-sea-look).
- **Harbour**: a port or coast in hazy, low sun, with land, trees, ships and quays drawn
  around the results. See [The Harbour look](cinematic.md#the-harbour-look).
- **Wave basin**: the run as a model in a laboratory hall, clear water over a painted floor. See
  [The Wave basin look](cinematic.md#the-wave-basin-look).
- **Open ocean**, **Wave flume**, **Underwater**, **Diorama** and **Diorama
  classic**: the other cinematic looks, with physically based materials, reflections
  and, under water, fog. Open ocean, Wave flume and Diorama show what Blender
  renders: ÆgirFrames' sky picture around the model (lighting it and reflected by
  the water, its sun where the look's sun is) and structures in ÆgirFrames' red
  (in their default colour); the bed keeps its colours (path traced, a bed in its
  default colours, by depth in `seabed`: dark rock, or land by height). Diorama classic keeps the earlier Diorama: a blue backdrop. See
  [Cinematic looks and path tracing](cinematic.md).

## The sun and the sky

*View → Sun and sky...* moves the light: **Direction** turns it around the vertical
(0° from +x, 90° from +y) and **Height** lifts it from just over the horizon
(long shadows) to straight overhead. The 3D view follows while the sliders move.
Your sun is saved with the session and used by films and by path tracing too;
**Look's own** gives the sun back to the look. In a script:

```python
session.set_sun(azimuth=200, elevation=20)  # degrees
session.set_sun()                           # the look's own sun again
```

In the Sea and Harbour looks the window also has a **Sky**: *clear*, *fair* (the Sea look's
own), *cloudy*, *overcast* or *hazy* (the Harbour look's own; `session.set_sky("overcast")`),
see [The Sea look](cinematic.md#the-sea-look). *View → Sea, Harbour and Wave basin looks...* sets what else
these looks draw: the background ocean, spray, grass, land, trees, ships, quays and the short
waves, and the hall of the Wave basin look, which has light of its own whatever the sun.

The sun casts shadows in the 3D view (in the looks that have them), not in 2D: a
2D view, from the top, the front or the side, is a drawing straight at the items.
Slices, the volume and iso-volumes cast none (they are views into the water); the
bed, the free surface and the structures do.

*View → Theme* switches the window between light and dark.

![The Ocean look](../images/view-ocean.png)

## Compare

*View → Compare side by side* (++ctrl+shift+2++) splits the view in two, one case
in each (with two cases open). The cameras and the time move together, so the
same wave can be compared in two runs. For their difference as a map and in numbers:
[Difference of two runs](scene.md#difference-of-two-runs).

## Same view for another run

A run is set up to be looked at: colours, a cut, the camera, the light. *View → Same view for another
run…* (++ctrl+shift+v++; also in the File menu, and a right click in the Scene panel) gives all of
it to another run:

1. The list has the other open cases and the runs in the same folder; *Another folder…* takes one
   from elsewhere.
2. **In its place** closes the run shown now and shows the other. **Beside it, to compare** keeps
   both, in two views with one camera and one time.
3. *Show*, or a double click on the run.

*Undo* brings back what was, in one step.

**What goes over**: the items with their colours, contour lines, arrows, cuts and names, and which are
switched off; the vertical scale and the calculated fields; the camera, 2D or 3D, the time, the sun
and the looks' settings; captions, shots and the camera path. Gauges, sections, discharge lines and
statistics maps placed in LAGOON are read anew from the other run's outputs (only those that are
switched on).

**Same colours for the same values**: automatic colour ranges are fixed as they are now, so two
pictures can be compared. With *Beside it* they are fixed in both runs. Without the tick each run keeps a
range of its own.

**What does not fit** is left out, and LAGOON says what and why: a slice where the other run wrote no 3D
output, a variable it does not have. What only the other run has stays as it opened. Another solver will
do: NHFLOW's view fits CFD as far as the outputs are alike. The models of a coupled run go together.

**Another size or place**: where the two domains share less than half of their length or width, cuts go
to the same share of the domain and the camera is moved and set back to match. Otherwise both stay
where they are, in metres.

*View → Save this view…* keeps it as a file (`.lagoonview`), *Use a saved view…* gives it to the case of
the selected item, today or next month. For many runs without a window:

```bash
for run in runs/*/; do lagoon-render "$run" "$(basename "$run").png" --like harbour.lagoonview; done
```

In a script:

```python
session.show_run("runs/run_2")                # in the place of the first case
session.show_run("runs/run_3", beside=True)
session.save_view("harbour.lagoonview")
done = session.use_view("harbour.lagoonview")
print(done.notes)                             # what did not fit
```

## Full screen

*View → Full screen viewer* (++ctrl+shift+f++) shows only the 3D view and the
player on the whole screen, for presentations; ++escape++ goes back.

## Images and screenshots

*File → Export image…* (++ctrl+shift+i++) draws the 3D view alone again, off
screen, as large as you choose: as on the screen, twice as sharp, Full HD, 4K or
8K wide, a width in pixels of your own, or a width in centimetres at a print
resolution (17 cm at 300 dpi: a journal's page width; the resolution is kept in
the file). The image frames what the view shows, and lines, markers and text keep
their share of it: a 4K image is the view drawn sharper, not smaller. The time and
the colour bars go where the legend layout puts them (*Legend…*). PNG, JPEG or
TIFF, by the file's end; the GPU draws up to 8192 pixels a side. In a script:

```python
from lagoonviz.render.offscreen import render_image
render_image(session, "view.tif", (2008, 1130), scale=2.5, legend=True, dpi=300)
```

*Renderer: Blender Cycles* path traces the image instead, as *Export animation*
does a film (see [Cinematic looks](cinematic.md)): the same scene, look, samples
and white water as a path traced film's frame at that time, in minutes rather than
at once, and without the time and colour bars. Any size; PNG, JPEG or TIFF.

*File → Save screenshot…* (++f12++) saves a quick picture of the whole window with
the 3D view in it. For a paper figure with axes, see *File → Export figure… → 3D
view*.

## Without a GPU

Without a usable GPU (or over a remote desktop without one), the window opens
with a note in place of the 3D view; plots, figures and scripts still work, and
`lagoon-render` can draw with Mesa's software driver on Linux.

## Speed or memory

*View → Memory use* chooses how much LAGOON keeps in memory to be fast:

| | Frames kept | Read ahead while playing | |
| --- | --- | --- | --- |
| **Performance (in memory)** | a quarter of the computer's memory (2 – 16 GB) | the whole play range, 6 threads | runs from memory from the second time round; a volume's cells kept for slices and iso-surfaces |
| **Balanced** (the default) | 1 GB | 8 frames, 4 threads | as LAGOON always did |
| **Low memory** | 256 MB | 2 frames, 2 threads | the cells read again for every slice: large volumes fit, playing is slower |
| **Streaming (very large cases)** | 768 MB | 6 frames, 4 threads | surfaces of more than 2.5 million points shown coarser while playing or dragging the timeline, at full detail as soon as the time stands still |

Frames played once come back from memory without reading the files again, as
long as they fit; films read ahead in the same measure. Whatever the mode, LAGOON
never reads further ahead than the frames fit (they would push out each other
before being shown). The choice is kept for the next start and applies at once
(frames beyond the new budget are let go). For `lagoon-render` and scripts,
`LAGOON_MEMORY=low` (or `performance`, `streaming`) does the same.

Iso-surfaces of large volumes (CFD's free surface, from 200 000 points per
frame) are cut in processes of their own in the Performance and Balanced modes:
one per reading thread, at most the computer's cores but one, so the frames read
ahead are cut side by side on all cores (Python cuts one at a time in threads).
Each process keeps the case open with what it learnt of its cells. In the Low
memory and Streaming modes (every process holds its own copy of the cells), and
with `LAGOON_CUT_PROCESSES=0`, the reading threads cut them as before. From a
LAGOON store only the levels the free surface passes through are read (and those
down to where its water-side colours are taken), not the whole volume. An
iso-surface's **Searched** setting, *near the surface* by default, reads even the
level set only around where the surface was in the frame before (and further where
it reached the edge of that: a rising surface is followed, a jump in time reads the
whole volume once). Drops and bubbles away from the surface are then not found:
*whole volume* finds them. While the time moves (playing, the timeline dragged),
the iso-surface of a volume of more than 1.5 million points is cut from every 2nd
(3rd, ...) grid line across, all levels of the band: about three times faster, the
surface within a cell of where it is; at full detail as soon as the time stands
still. Films and stills are always at full detail.

### Very large cases

Cases of 100 million cells and more (a free surface of 10 million points and
more) open in a moment: LAGOON reads a frame when it is shown, not before.

- **Streaming** is for playing them. While the timeline plays or is dragged, a
  free surface from a LAGOON store is read at every 2nd, 3rd, ... grid line, to
  about 2.5 million points; when it stops, the frame comes in at full detail. The
  bed and other surfaces that do not change are always at full detail. Films and
  stills are always made at full detail, whatever the mode. Opening a case of
  more than 5 million points a frame in another mode, the status bar says so.
- Items that are **switched off** (the volume a case opens with, for one) are
  not read at all, neither while playing nor for films: tick them to see them.
- Fields that are the **same in every output** (FNPF's still water depth, its
  coastline) are read once.
- The **automatic colour range** of a large surface comes from tiles spread over
  it in a few outputs, not from whole outputs.

