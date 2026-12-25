# Timeline and camera paths

## Playing

The **Timeline** panel steps through the outputs of the open cases:

- the buttons go to the start of the play range, the previous and the next
  output, and the end of the play range, and play or pause (++space++ in the 3D
  view);
- ++cmd+left++ and ++cmd+right++ on a Mac (++ctrl+left++ and ++ctrl+right++ on
  Windows and Linux) go one output back or forth, wherever the keyboard is
  (*View → Previous frame*, *Next frame*); ++cmd+f++ (++ctrl+f++) fits the colour
  range of the selected item to the frame shown (*View → Fit range to this frame*);
- the slider jumps to where it is clicked and follows the mouse while held;
- the number box sets the playback speed in frames per second (up to 240).

The **play range** is marked on the slider by two thick stripes, at its ends to
begin with. Drag them to play only a part of the run: playing starts at the left
stripe and goes up to the right one, the slider outside is dimmed. With the
**repeat** button on (the default) the range plays again and again; off, playing
stops at its end. The range is saved with the session, *Export animation* starts
from it, and so do films made by `lagoon-render` or a script
(`session.set_play_range(1.0, 2.5)`; `session.set_play_range()` for all of it).

The label shows the time in seconds when it is known, and the output number.
Playing waits for each frame to be read, and reads the next ones ahead, so it
never skips a frame; a long run plays as fast as the disk allows.

## Smooth playing

A run writes an output every half second, say; played one after the other the waves jump.
With **Smooth** on, LAGOON plays at the real speed and draws pictures between the outputs
too. The arrow beside it opens a menu with other speeds in words (*Slow motion, 4 × slower*,
*Real speed*, *5 × faster*); choosing one also switches it on. Any other speed can be typed at
the right end of the timeline: 1 × is real, 0.25 × slow motion, 10 × ten times as fast. LAGOON
begins with the speed that suits
the run: the real one for waves, more where the outputs are minutes or hours apart (a storm
surge or a river would stand still at 1 ×), less for a run that is over in a second. A computer that cannot draw 25 pictures a
second leaves some out and keeps the speed; below about eight a second it plays slower
rather than less smoothly.

- **The water** goes on from output to output by REEF3D's own surface velocity, which says
  how fast the surface rises at every point; crests keep their height, where mixing two
  outputs would flatten them. A surface without its full velocity (SFLOW's) follows a curve
  through four outputs.
- **Boats, bodies, stones, mooring lines, nets, membranes** and cuts across the volume
  move on a smooth curve through the outputs. In the Sea look foam and spray go with them,
  the spray at its true speed.
- **CFD's free surface**, with iso-surfaces, iso-volumes, slices and streamlines, is cut
  from the volume at the time between: the level set and the other variables are taken along
  with the flow from the output before and the one after, so jets fly on and splashes do not
  fade out and in. Also with mesh refinement, and the free surface that REEF3D writes itself
  (`P 180`). This takes longer than a picture at an output: about half a second for a small
  tank, some seconds for ten million cells or a refined run, where a film is the better choice.
  A splash that comes and goes between two outputs is in none of them, and not in the film:
  outputs every 0.02 - 0.05 s show those of a laboratory tank.
- What gains or loses points on the way (particles born), and a CFD tank that is shaken or
  tilted, stays as it is until the next output.

These pictures are drawn, not computed. Values, plots and probes are always those of
REEF3D's outputs, and once playing pauses the view shows the nearest output. The outputs
have to follow the waves: some six a period or more. With fewer LAGOON draws a guess. It says
so when *Smooth* is switched on and in *Export animation*, with the `P 30` that would do, and
again when playing pauses or the film is done. Where outputs are missing nothing is drawn between. When playing waits for a picture the
status bar says for which.

## Camera keyframes

A film can move the camera. A **camera keyframe** keeps the 3D view as it is at
the current time:

1. Go to a time, set up the view, and press the key button on the timeline (or
   *View → Camera path → Add camera keyframe*, ++ctrl+k++).
2. Go to a later time, change the view, add another keyframe. And so on.

The slider marks the keyframes with small diamonds. With the **camera path** on
(the button beside the key button, or *View → Camera path → Follow camera path*),
the 3D view, and every film made from it, follows a smooth path through the
keyframes: it eases in at the first, passes the others without a jolt, and comes
to rest at the last. Before the first keyframe and after the last, the camera
stays put.

*Remove camera keyframe* takes away the one at the current time, *Clear camera
keyframes* all of them. Keyframes are saved with the session and written into its
script.

## Orbit

*View → Camera path → Orbit around the scene* makes the keyframes of one turn
around the middle of what is shown, from the first output to the last, starting
from the view as it is: a quick showcase film. In a script,
`session.orbit_camera(degrees=90)` turns by any angle.
