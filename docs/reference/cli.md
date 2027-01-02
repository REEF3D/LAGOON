# Command line

## lagoon

The application.

```text
lagoon [PATH] [--version] [--dev-remote DIR]
```

| | |
| --- | --- |
| `PATH` | a session (`.lagoon-session`), a REEF3D case folder, an output folder or file, or a LAGOON store to open; `ssh://user@host/folder`: a case [on another computer](../guide/runs.md#a-case-on-another-computer) |
| `--version` | print the version |
| `--dev-remote DIR` | developer testing: take screenshots and simple actions from `DIR/request.json` |

`python -m lagoonviz` does the same.

## lagoon serve

LAGOON next to the data, without a window, for a LAGOON on another computer, which
starts it over SSH ([A case on another
computer](../guide/runs.md#a-case-on-another-computer)). There is no need to start it
yourself.

```text
lagoon serve --stdio [--workers WORKERS] [--verbose]
```

| | |
| --- | --- |
| `--stdio` | talk over stdin and stdout (the only way there is) |
| `--workers WORKERS` | threads that read, and the most cores used (default 4) |
| `--verbose` | log every request, its time and size |

## lagoon-render

Images and films without a screen: on a cluster, in a batch job, or for a figure
at a size the window does not have.

```text
lagoon-render SOURCE OUTPUT [options]
```

| | |
| --- | --- |
| `SOURCE` | a case folder, an output file, a `.lagoon-session` or a `.py` script |
| `OUTPUT` | an image (`.png`) or a film (`.mp4`, `.mov`) |
| `--time TIME` | the time (or output) to show |
| `--size SIZE` | image size, e.g. `1920x1080` (default `1600x900`) |
| `--view VIEW` | `perspective`, `top`, `front`, `right`, or the 2D views `2d`, `2d-front`, `2d-right` (default: the session's view) |
| `--like VIEW` | show the case as a saved view does (*View → Save this view…*, `.lagoonview`): items, colours, cuts, camera; what does not fit is printed |
| `--style STYLE` | the look (default: that of `--like`, else `studio`): `studio`, `ocean`, `sea`, `harbour`, `open_ocean`, `wave_flume`, `underwater` |
| `--fps FPS` | films: frames per second (default 25) |
| `--start START` | films: the first output (default: the first with data) |
| `--end END` | films: the last output (default: the last) |
| `--every EVERY` | films: every n-th output |
| `--smooth [SPEED]` | films: draw between the outputs too, at SPEED times the real speed (without a number: 1, or what suits outputs far apart) |
| `--shots` | films: the session's shots (*View → Shots for films...*), one after the other, each with its camera, part of the run and speed |
| `--engine ENGINE` | `pygfx` (LAGOON's own renderer, the default) or `cycles` (path traced by Blender) |
| `--samples SAMPLES` | Cycles: samples per pixel (default 64) |
| `--blender BLENDER` | Cycles: the Blender executable (default: found) |
| `--fresh` | Cycles: render every frame again, instead of keeping the frames rendered before from the same data, camera and settings |
| `--white-water {none,light,medium,heavy}` | Cycles: how much foam, spray and bubbles where the free surface breaks (default medium) |
| `--no-foam` | Cycles: no white water (as `--white-water none`) |

```bash
lagoon-render ~/runs/flume view.png --time 120 --size 1920x1080
lagoon-render flume.lagoon-session flume.mp4 --start 100 --end 400 --every 2
lagoon-render flume.lagoon-session still.png --engine cycles --style open_ocean
lagoon-render ~/runs/flume_2 view_2.png --like flume.lagoonview
```

## lagoon-convert

REEF3D's VTU/VTP output to a [LAGOON store](../guide/format.md). Run again, it
appends the outputs written since.

```text
lagoon-convert CASE [options]
```

| | |
| --- | --- |
| `CASE` | the REEF3D case folder |
| `--out OUT` | the store to write (default `CASE/REEF3D_<SOLVER>.lagoon`) |
| `--outputs OUTPUTS` | what to convert, comma separated: `volume`, `free_surface`, `bed`, `bodies`, `particles`, `dem`, `ice`, `rods`, `mooring`, `net`, `series`, `profiles`, `amr` (default: everything there is) |
| `--limit LIMIT` | convert at most this many outputs per stream |
| `--shard-time SHARD_TIME` | outputs per shard file (default 16) |

## lagoon-setup

A case's set-up, from its input files, in plan and side view: the domain and its
sides, relaxation zones, gauges, probes, bodies, structures, solids
([Case set-up](../guide/setup.md)).

```text
lagoon-setup CASE [OUTPUT] [options]
```

| | |
| --- | --- |
| `CASE` | the case folder, with `control.txt` and/or `ctrl.txt` |
| `OUTPUT` | the figure (default `<case>-setup.pdf` beside the case); PDF, SVG, EPS, PNG, TIFF |
| `--width WIDTH` | width in mm (default 140) |
| `--style STYLE` | `REEF3D` (default), `Journal (serif)`, `Presentation` |
| `--describe` | print the main facts of the input instead |

```bash
lagoon-setup ~/runs/flume
lagoon-setup ~/runs/flume flume.png --width 190 --style Presentation
lagoon-setup ~/runs/flume --describe
```

## lagoon-post

Runs post-processed in a batch, without a screen, and a table over them: wave spectra, reflection
and spurious waves of wave tanks ([what it works out](../guide/plots.md#wave-tanks-in-a-batch));
discharge, water balance, flooded land and GIS maps
([what they are](../guide/plots.md#discharge-and-flood-of-many-runs)); pictures of the 3D view at given
times.

```text
lagoon-post CASE [CASE ...] [options]
```

| | |
| --- | --- |
| `CASE` | case folders, or folders of case folders |
| `--table TABLE` | write a table with a row per case (CSV, or Excel with `.xlsx`); with wave tanks and floods among the cases two: a sheet each, or `<name>-flood.csv` beside the CSV |
| `--new` | only the cases run, changed or asked for with other settings since the last time; the table has all of them |
| `--jobs JOBS` | so many cases at the same time (default 1) |
| `--skip SKIP` | leave out, comma separated: `spectra`, `reflection`, `spurious`, `discharge`, `flood`, `pictures` |
| `--recipe RECIPE` | the settings from a JSON file (as `nwt.json` keeps them under `recipe`); the options go first |
| `--from START`, `--to END` | the time window [s] (default: from when the waves have passed the last gauge) |
| `--gauges GAUGES` | the gauges for reflection and spurious waves, e.g. `P1,P2,P3` (default: those between the generation zone and the beach, in front of a structure) |
| `--depth DEPTH` | water depth at the gauges [m] (default: from ctrl.txt) |
| `--waves {auto,regular,irregular}` | the kind of waves (default: B 92) |
| `--period PERIOD`, `--height HEIGHT` | the target wave: T or Tp [s], H or Hs [m] (default: B 93, B 91) |
| `--lines CASE` | the discharge lines and balanced areas placed in this case, for every case (default: each case's own) |
| `--balance` | the water balance of the whole domain as well |
| `--flood {auto,yes,no}` | the land that was flooded (default `auto`: of SFLOW, NHFLOW and FNPF runs without waves) |
| `--gis` | maps of the whole run as GeoTIFF and GeoPackage; `--crs EPSG:25832`, `--cell` (a pixel [m]), `--depths 0.5,1,2` (the area under water divided) |
| `--time TIME` | the times to show, comma separated: seconds, `end`, or `from:to:step` (default `end`) |
| `--view VIEW` | `auto` (a 2D flume from its side), or a view of `lagoon-render` |
| `--size SIZE` | picture size, e.g. `1920x1080` (default `1600x900`) |
| `--style STYLE` | the look, as `lagoon-render` |
| `--session SESSION` | show every case as this saved session shows its case: items, colours, camera |
| `--figures {png,pdf,svg}` | format of the figures (default `png`) |

```bash
lagoon-post ~/runs/flume
lagoon-post ~/runs/beach --time 20,40,end --table beach.csv
lagoon-post run_*/ --gauges P1,P2,P3 --from 60 --session look.lagoon-session
lagoon-post ~/runs/beach --new --jobs 4 --table beach.xlsx
lagoon-post ~/runs/floods --lines ~/runs/floods/001 --balance --gis --table floods.xlsx
```

It writes into each case's `LAGOON_Post`: `nwt.json` (all numbers, the notes and the
settings), `gauges.csv`, `spectra.png`, `reflection.png`, `spurious.png`, `discharge.png`,
`balance.png`, `flood.png`, `flood-area.png`, `view-t<time>s.png` and the GIS maps; the tables of the
lines into its `LAGOON_Gauges`. The exit code is 1 when a case could not be done; the others are.

## lagoon-report

A case as a Word or PDF file: what it is, its sketch, the settings in plain words, the
input check, and how the run went with its main numbers and time series
([Case report](../guide/runs.md#a-case-as-a-report)).

```text
lagoon-report CASE [OUTPUT] [--title TITLE] [--files] [--no-water]
```

| | |
| --- | --- |
| `CASE` | the case folder |
| `OUTPUT` | the file, `.docx` or `.pdf` (default `<case>-report.docx` in the case folder) |
| `--title TITLE` | its title instead of the folder's name |
| `--files` | with `control.txt` and `ctrl.txt` at the end |
| `--no-water` | without the discharge, water balance and flooded land, for which the outputs are read |

## Environment variables

| | |
| --- | --- |
| `LAGOON_BLENDER` | the Blender executable for path tracing |
| `LAGOON_CUT_PROCESSES` | processes cutting the iso-surfaces of large volumes (CFD's free surface); `0`: cut in the reading threads (see [The 3D view](../guide/viewport.md#speed-or-memory)) |
| `LAGOON_DIVEMESH` | the DIVEMesh program (`DiveMESH`) the set-up runs |
| `LAGOON_LOG` | write the application's log to this file (default: `~/Library/Logs/LAGOON/lagoon.log` on macOS, `~/.cache/lagoon/lagoon.log` on Linux, `%LOCALAPPDATA%\LAGOON\lagoon.log` on Windows; the run before is kept as `lagoon-previous.log`, with the trace of a crash) |
| `LAGOON_MEMORY` | memory use: `performance`, `balanced` (the default), `low` or `streaming` (see [The 3D view](../guide/viewport.md#speed-or-memory)) |
| `LAGOON_REMOTE_COMMAND` | what starts LAGOON on another computer, run by `sh` there (default: `lagoon`, on the `PATH` or in `~/.local/bin`), e.g. `module load Python && ~/venv/bin/lagoon` |
| `LAGOON_SERVE_WORKERS` | on the other computer: threads and cores `lagoon serve` uses (default 4) |
| `LAGOON_SSH` | the ssh program, with arguments, that connects to other computers (default `ssh`) |
| `LAGOON_NO_GPU` | start the window without the 3D view (e.g. over a remote desktop) |
