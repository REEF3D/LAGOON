# Films

*File → Export animation…* (++ctrl+shift+e++) films the 3D view over the
timeline into an MP4. Frames are drawn off screen at the size of the film, so the
film is smooth whatever the window does. A progress dialog shows how far it is;
*Stop* ends the film early and keeps what is done.

| Setting | |
| --- | --- |
| File | where the `.mp4` goes (by default next to the case) |
| Size | the 3D view's shape at Full HD, HD or 4K width, or 16:9 sizes up to 4K |
| Frames | from, to, and every how many, numbered as on the timeline |
| Motion | *Smooth* draws between the outputs too, at so many times the real speed: a film at 25 frames per second from outputs every half second ([Smooth playing](timeline.md#smooth-playing)); *every* does not count then |
| Frames per second | of the film |
| Show | the time and colour bars on the frames; *Legend…* places them |
| Renderer | LAGOON's own (fast, as the 3D view draws), or Blender Cycles (path traced, see [below](#path-traced-films)) |

The film shows what the 3D view shows: its items, look and camera, or the camera
path when it is on ([Timeline and camera paths](timeline.md)). Pick a size with
the 3D view's shape so the film frames exactly what the view shows; a different
shape shows more at the sides or above and below.

From 2560 pixels wide, a Mac encodes the film with its video hardware, which
keeps 4K films fast. Without `imageio-ffmpeg`, numbered PNG frames are written
instead of the MP4.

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
time and the colour bars move to the upper right where a caption stands in their corner.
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
)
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
