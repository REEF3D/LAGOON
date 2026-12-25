# Architecture

```
lagoonviz.gui      PySide6 windows and panels      -> may import render, core
lagoonviz.render   pygfx scene, offscreen images,  -> may import core, never Qt
                   films, figures (matplotlib),
                   cinematic looks, path tracing
lagoonviz.core     scene, kinds, commands, session -> no Qt, no GPU, no plotting
                   camera paths, figure templates,
                   analysis, the converter
  core.data        VTK XML reader, REEF3D cases,
                   AMR, LAGOON stores, merging,
                   cache, loader                   -> NumPy only
  core.remote      cases on another computer:     -> as core.data
                   the server (lagoon serve), the
                   client, the case's proxy
  core.geo         CRS transforms, map tiles,
                   GeoTIFF, bathymetry -> geo.dat  -> NumPy, SciPy, Pillow
                                                      (pyproj, rasterio if there)
lagoonviz.plugins  readers for other codes (later) -> may import core, render
lagoon_format      data format, MIT                -> never imports lagoonviz
```

Blender is never imported: `render.pathtrace` writes the scene to a folder and
runs Blender as a separate process on `render/blender_cycles.py`, a script that
uses only Blender's own Python.

## Data flow

1. A user action in the GUI (menu, scene tree, properties panel, console) calls a
   `Session` method, e.g. `session.set_property(id, "opacity", 0.5)`.
2. `Session` creates a command and runs it on the `CommandStack`.
3. The command changes the `Scene`; the scene notifies its observers.
4. `SessionBridge` turns core notifications into Qt signals; panels update.
5. The stack's history is the recorded script (`Session.to_script()`), shown live in
   the Python console.

## From files to pixels

1. `Session.open_case(path)` runs one `OpenCase` command: a `case` item (the path)
   and items for the latest run's free surface and bed. Only descriptions go into
   the scene; the data stays on disk.
2. `DataManager` (`session.data`) opens the case (`core.data.reef3d.open_case`):
   each `REEF3D_*` folder becomes a `Dataset` whose frames are the numbered files.
3. For an item and the scene time it builds a `FrameKey` (case, dataset, frame,
   arrays). The `FrameCache` holds recent frames; the `BackgroundLoader` reads
   missing ones in worker threads and prefetches ahead while playing.
4. A frame is read with `vtkxml.read_piece` per MPI piece (only the arrays needed)
   and merged with a `MergePlan` made once per dataset. Volumes keep only their
   outer surface. Normals are computed in the worker thread.
5. `DataManager.display` turns the mesh into plain arrays for an item's settings
   (exaggeration, colour range, colour map): a `DisplaySurface`.
6. `render.scene3d.SceneRenderer` puts those arrays into pygfx buffers (updated in
   place while the topology stays the same). The GUI viewport and
   `render.offscreen` use the same renderer, so screen and headless images match.
   Films (`render.movie`) and the 3D panels of figures (`render.figure`) render
   off screen the same way; path tracing (`render.pathtrace`) hands the same
   arrays to Blender.

## The large classes and their parts

Four subjects are too large for a file each. The class or function keeps its place and name
for everyone who imports it; what it does sits in parts by subject:

| Import from | The parts |
| --- | --- |
| `core.session.Session` | `core/session_parts/`: `cases`, `inputs`, `rivers`, `coral`, `blocks`, `earth`, `sea`, `items`, `view`, `files` |
| `gui.main_window.MainWindow` | `gui/window/`: `building` (docks, menus, toolbar), `modes`, `items`, `views`, `files` |
| `render.scene3d.SceneRenderer` | `render/scene_parts/`: `water`, `stand`, `light`, `overlays`, `camera` |
| `core.data.reef3d.open_case` | `core/data/reef3d_*.py`: `roles`, `values`, `dataset`, `solids`, `outputs` |

A part is a class without state of its own (`class ViewPart`), one of the bases of the large
class; `__init__` with all attributes stays there. What several parts need is in `common.py`.
A new method goes to the part of its subject. In tests, patch a function where it is used:
`core.data.reef3d_dataset.plan_cut`, not `core.data.reef3d.plan_cut`.

## A case on another computer

`open_case("ssh://user@host/folder")` returns a `RemoteCase`: a `Case` whose datasets
(`RemoteDataset`) know from the start what can be known without reading a frame, and
ask the server for the rest with the methods every `Dataset` has. The split lies
under `DataManager.load_key`, at the dataset, not in it: what else reads a dataset
(the path tracer's white water, colour ranges, statistics, the still water level)
works unchanged, and what depends on the scene (mirror image, 2D width, calculated
fields, cuts by solids, colours) is done here, of the frame in the cache.

- `remote.client` starts `ssh ... lagoon serve --stdio` once per computer and matches
  answers to requests by number, for any number of threads. It gives up a connection
  that says nothing (a ping every 15 s), and `connect(again=True)` makes a lost one
  again, with pauses. `remote.case._Link` opens the case there anew and checks that its
  outputs are the same, so a dataset never notices.
- The window's thread never waits for the other computer for more than
  `client.WINDOW_SECONDS` (`client.window_is_here`): it gets a `RemoteError`, and the
  answer when it asks again (`client.arrived`). What a window draws at once is read
  ahead in the thread that opens the case (`RemoteCase.read_ahead`).
- `remote.askpass`: ssh's questions, handed to the window (`gui.open_remote`).
- `remote.protocol`: a JSON header and raw arrays, both with their length in front.
  No pickle: a message is data, never code, on either side.
- `remote.packing` leaves out what the frame before had already (the sender keeps
  count of what the receiver has, `Memory`) and packs the rest, losslessly.
- `remote.server` calls only the methods named in `METHODS`, which all only read.
- `remote.mirror` lays the case's small input files into a read-only folder of the
  session, `Case.path`, for all that reads `ctrl.txt`, `control.txt` or the run log.
  Code that writes into a case folder calls `remote.refuse_to_write(path)` first.

A new method of `Dataset` that reads frames and is called from outside it needs its
line in `RemoteDataset` and in `METHODS`.

## Key rules

- Item ids are deterministic (`<kind>-<n>`), including across undo, so recorded
  scripts replay to the same scene.
- Property values are validated in the core (`kinds.validate`), so scripts and the
  GUI follow the same rules. The properties panel is generated from the kind specs.
- Slider and spin-box drags fold into one undo step (`merge=True`, `end_merge()`).
- Time is view state, not an undo step.
- The scene tree updates entries in place on changes, never rebuilding the entry
  that is emitting a Qt signal.
- Readers and geometry live in the core and are tested with small synthetic runs
  written like REEF3D writes them (`tests/reef3d_fixtures.py`).
- The camera is view state stored in the scene (saved with the session, not undoable).
