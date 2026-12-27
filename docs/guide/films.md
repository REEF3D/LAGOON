# Films

*File → Export animation…* (++ctrl+shift+e++) films the 3D view over the
timeline into an MP4. Frames are drawn off screen at the size of the film, so the
film is smooth whatever the window does. A progress dialog shows how far it is;
*Stop* ends the film early and keeps what is done.

| Setting | |
| --- | --- |
| File | where the `.mp4` goes (by default next to the case) |
| Size | the 3D view's shape at Full HD, HD or 4K width, or 16:9 sizes up to 4K |
| Part of the run | from and to, numbered as the frames on the timeline, with the times beside them |
| Motion | *One picture per output*, or *Smooth*: also draw the motion between the outputs, see [below](#smooth-films) |
| Pictures per second | of the film |
| Show | the time and colour bars on the frames; *Legend…* places them |
| Renderer | LAGOON's own (fast, as the 3D view draws), or Blender Cycles (path traced, see [below](#path-traced-films)) |

The film shows what the 3D view shows: its items, look and camera, or the camera
path when it is on ([Timeline and camera paths](timeline.md)). Pick a size with
the 3D view's shape so the film frames exactly what the view shows; a different
shape shows more at the sides or above and below.

From 2560 pixels wide, a Mac encodes the film with its video hardware, which
keeps 4K films fast. Without `imageio-ffmpeg`, numbered PNG frames are written
instead of the MP4.

## Smooth films

A run writes an output every half second, say. *One picture per output* shows them one after the
other: the film's speed follows from their interval and the pictures per second, and the motion
jumps where they are far apart. *Outputs* takes all of them, or every second, third, ...

*Smooth: also draw the motion between the outputs* makes a film that runs evenly at the speed
you choose, whatever the interval of the outputs ([what moves and how](timeline.md#smooth-playing)):

- **Speed**: in words (*Real speed*, *Slow motion, 4 × slower*, *5 × faster*) or as a number.
- **Length**: how long the film gets. Type a length and the speed follows.

The line *Film* gives the length and the number of pictures before anything is drawn. The dialog
says there too if the outputs are too far apart for the waves (with the `P 30` that would do), or
why a run cannot be filmed smoothly: a single output, or outputs whose times are not known. It
opens as the timeline plays, or with the settings of the last film. Films of
[shots](#shots) are smooth, each shot at its own speed; Blender Cycles films have one picture
per output.

## The time and the colour bars

*View → Legend…* (also *Legend…* in the export dialog) says where films put them
and how they look: the corner of the colour bars and the corner of the time (or
no time), the bars' length (of the film's width) and thickness, the text size,
and a light box behind them. Sizes follow the film: a 4K film gets them twice
as large as Full HD. Each bar is the item's: on or off, its title, numbers and
ticks ([Colours](scene.md#colours)). The same dialog switches off the colour bars
under the 3D view. The settings are kept with the session; in a script:

```python
session.set_legend(bars="lower right", time="upper left", length=0.35, box=True)
write_movie(session, "wave.mp4", legend=True)
```

## Captions

*View → Captions...* puts words and numbers on films and saved images: a title and a line
under it (upper left), a note (lower right, such as *8 times real time*) and numbers along
the lower edge that go with the time. A number is a column of a time series of the run:
wave gauges, forces, motions, or REEF3D::CORAL's output (`REEF3D_CORAL/*.dat`). Several columns,
by commas or with `*`, give the highest of them. *Now* shows each at the time of the view. The
time and the colour bars move to a free corner where a caption stands in theirs.

**Logo** puts a logo in a corner: REEF3D's, LAGOON's, or a picture file (best a PNG with a
transparent ground), as large as you like and on a light plate, so that it is seen on dark water.
The session keeps the place of the file, not the picture.

In a script:

```python
session.set_captions(
    title="REEF3D::SFLOW + CORAL",
    subtitle="a 368 m ship passes the Athabaskakai, Hamburg",
    note="8 times real time",
    numbers=[
        {"label": "Passing ship", "value": 8, "unit": "knots", "decimals": 0},
        {"label": "Ship at the quay", "source": "coral_berth", "columns": "kcs_x",
         "unit": "m", "from_start": True, "signs": ["forward", "aft"]},
        {"label": "Highest load in its lines", "source": "coral_berth",
         "columns": "peg_*_tension", "factor": 0.001, "unit": "kN", "decimals": 0},
    ],
    logo="REEF3D",                            # "LAGOON", or a picture file
    logo_corner="upper right", logo_size=1.0, logo_plate=True,
)
```

## Shots

*View → Shots for films...* cuts a film from several cameras. A shot is a camera with the part
of the run it shows. Set the 3D view and the time where a shot begins, and press *Add this
view*; the table has its start, its end, its **speed** (times the real speed, so one shot can
be slow motion and the next one fast) and its **fade** in seconds, from and to black. For a
camera that travels, set the view and the time where the shot ends, and press *Ends here*.
*Play* shows a shot in the 3D view, with its camera.

*Goes with* lets the camera go with a floating body of the run, or one
[moved by a file](scene.md#a-body-moved-by-a-file): *Behind it* and above, *Beside it* (on the
side the view was on), *On board*, or *As the view is now*, going along without turning. It
follows softly, as if held by hand: over half a second for a kayak, some seconds for a ship.
*View → Go with a body* does the same in the 3D view, without shots; films, too, then follow
unless they are made of shots.

**What a shot shows.** A film can go from the realistic water to the results without a second
film to cut in:

- *Colours as now* keeps for the shot which items are ticked now, their colours (variable, colour
  map, range, contour lines, arrows, ...) and the settings of the Sea and Harbour looks. The 3D
  view can be changed for the next shot then. *Play* shows the shot in its own colours, and the
  view gets its own back when it stops. Press the button again to let them go: the shot is filmed
  as the 3D view is then.
- *Captions...* gives the shot a title, a line under it, a note and numbers of its own, in place
  of the film's. The film's logo stays.

The column *Shows* says which of the two a shot has. With *Colours of the results* at 80 % in
[the look](cinematic.md#results-on-the-realistic-water) the foam stays on the coloured water.

*Suggest shots* finds shots that suit the open case, and *File → One-click film...* does that and
goes on to the export. LAGOON looks through some outputs of the run for the open sea, what stands
in the water, and the time and place of the highest wave. It makes an overview, a view from low at
the water, a flight along the structure or the shore, the largest wave from near, a shot beside a
single body that floats, and one back out, 6 s each. In a flood the overview shows the whole
run; one on land, far above the still water, is filmed where it runs through the town. The camera
stays over the ground, the structures and the crests of the results, and over the roofs of the
run's own buildings where these are drawn; drawn trees and the houses round the domain it does
not know of. They are ordinary shots: change, move or remove them.

Shots follow each other in the order of the table and need not be in the order of time. *File →
Export animation* films them with *Cameras: the shots of View → Shots*; always smoothly, so
also between the outputs, where the output times are in seconds. In a script and without a screen:

```python
session.suggest_shots()                    # found from the results; or your own:
session.add_shot(420, 520, speed=8, name="Bow", view=bow)      # without view: the camera now
session.add_shot(520, 700, speed=16, view=above, to=quay, fade=0.5)
session.add_shot(27, 40, view=low, follow={"item": "moving-1", "mount": "chase"})
session.set_property("free_surface-1", "variable", "velocity")   # another variable, and
session.set_sea_look(results=0.8)                                # the next shot keeps it
session.add_shot(100, 120, view=above, shows="now", captions={"title": "Speed of the water"})
write_movie(session, "film.mp4", style="harbour", smooth=True, shots=True)

session.follow_body("body-1", "side")     # without shots; None: with none any more
```

```bash
lagoon-render passage.lagoon-session film.mp4 --style harbour --shots
```

## Without a screen

```bash
lagoon-render flume.lagoon-session flume.mp4 --size 1920x1080 --fps 25
lagoon-render ~/runs/flume flume.mp4 --start 100 --end 400 --every 2 --style ocean
lagoon-render ~/runs/harbour harbour.mp4 --style sea --smooth        # real speed
lagoon-render ~/runs/harbour slow.mp4 --style sea --smooth 0.25      # slow motion
```

In a script:

```python
times = smooth_times(session, fps=25, speed=1.0)
write_movie(session, "harbour.mp4", times, fps=25, style="sea", smooth=True)
times = smooth_times(session, fps=25)  # the speed that suits the run: a surge's is not 1
```

A saved session brings its items, view and camera path; a case folder is shown as
it opens. See [Command line](../reference/cli.md#lagoon-render).

## Path-traced films

With *Renderer: Blender Cycles*, each frame is path traced by Blender: light
reflected and refracted by the water, soft shadows. This takes minutes per frame
instead of a fraction of a second; see
[Cinematic looks and path tracing](cinematic.md#path-tracing-with-blender).
