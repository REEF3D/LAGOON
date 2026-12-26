# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Post-processing of runs in a batch, without a screen: for every case the wave spectra,
the reflection, the spurious waves (:mod:`lagoonviz.core.nwt`), the discharge through lines,
the water balance and the flooded land (:mod:`lagoonviz.core.flood`) and pictures of the 3D
view, and a table over all cases::

    lagoon-post run/                                   # one case
    lagoon-post campaign/ --table nwt.csv              # every case folder in it
    lagoon-post a/ b/ c/ --time 20,40,end --view 2d-right
    lagoon-post a/ b/ --from 40 --to 80 --gauges P1,P2,P3
    lagoon-post a/ b/ --time 30 --session look.lagoon-session
    lagoon-post campaign/ --new --jobs 4 --table nwt.xlsx   # only the runs new since
    lagoon-post floods/ --lines floods/Q100 --balance --gis --table floods.xlsx

Into ``<case>/LAGOON_Post``: ``nwt.json`` (all numbers, the recipe and notes),
``gauges.csv``, ``spectra.png``, ``reflection.png``, ``spurious.png``, ``discharge.png``,
``balance.png``, ``flood.png``, ``flood-area.png``, ``view-t<time>.png`` and the GIS maps.
The Run mode does the same after every run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from lagoonviz.core.nwt import (
    MOST_PICTURES,
    POST_FOLDER,
    RESULT_FILE,
    VIEWS,
    Recipe,
    Result,
    analyse,
    flood_table,
    picture_times,
    read_result,
    up_to_date,
    write_result,
    write_table,
)

log = logging.getLogger(__name__)
#: most gauges in the figure of the spectra
SPECTRA = 6


# ======================================================================== pictures
def _case_session(folder: Path, recipe: Recipe):
    """(the case opened for its pictures, the view, the vertical exaggeration LAGOON
    chose): with the look of a saved session if the recipe names one."""
    from lagoonviz.core import Session

    if recipe.session:
        session = Session.open(Path(recipe.session).expanduser())
        case = next((i for i in session.scene if i.kind == "case"), None)
        if case is None:
            raise ValueError(f"{recipe.session}: no case in the session")
        session.set_property(case.id, "path", str(folder))
        return session, (None if recipe.view == "auto" else recipe.view), 0.0
    session = Session()
    case_id = session.open_case(folder)
    if recipe.view != "auto":
        return session, recipe.view, 0.0
    size = _flume(folder)
    if size is None:
        return session, "perspective", 0.0
    # a 2D flume: from its side, the water column where it was written, drawn higher
    length, height = size
    width, tall = recipe.pixels
    scale = float(np.clip(0.4 * length * tall / width / max(height, 1e-9), 1.0, 20.0))
    scale = float(f"{scale:.1g}") if scale > 1.5 else 1.0
    session.set_exaggeration(case_id, scale)
    for item in list(session.scene):
        if item.kind == "volume":
            air = "phi" in session.data.dataset(item.id).components
            if air:  # CFD: the water alone, not the air's velocities over it
                session.add_iso_volume(case=case_id, name="Water", variable="velocity")
            else:
                session.set_visible(item.id, True)
        elif item.kind == "iso_surface":  # CFD's free surface: the water's upper edge
            session.set_visible(item.id, False)
        elif item.kind in ("free_surface", "bathymetry"):  # lines, without a colour bar
            session.set_property(item.id, "side_line", 3.0)
            session.set_property(item.id, "variable", "none")
    return session, "2d-right", scale


def _output_times(session, folder: Path) -> list[str]:
    """Without a run log an output's time is its number times P 30: put right where the
    free surface has an interval of its own (P 182), its volume then switched off (its
    outputs are numbered by themselves). Returns notes."""
    if session.data.logged_times() is not None:
        return []
    from lagoonviz.core.data.controlfile import read_commands

    ctrl = read_commands(folder / "ctrl.txt")
    own = ctrl.value("P 182") or 0.0
    surface = [i for i in session.scene if i.kind == "free_surface" and i.visible]
    if not surface or own <= 0 or own == (ctrl.value("P 30") or 0.0):
        return []
    case = session.data.case_item(surface[0].id)
    session.set_property(case.id, "print_interval", own)
    hidden = [i.id for i in session.scene if i.kind != "free_surface" and _over_time(session, i)]
    for item_id in hidden:
        session.set_visible(item_id, False)
    return ["pictures: the free surface alone (no run log to match the 3D output to it)"] * bool(
        hidden
    )


def _over_time(session, item) -> bool:
    """Whether a visible item shows outputs that change over time."""
    if not item.visible or item.kind in ("case", "bathymetry"):
        return False
    dataset = session.data.dataset(item.id) if item.id in session.data.data_items() else None
    return dataset is not None and len(getattr(dataset, "frames", ())) > 1


def _flume(folder: Path) -> tuple[float, float] | None:
    """(length, height) of a 2D flume along x (one cell across), else None."""
    from lagoonviz.core.data.setup import read_setup

    setup = read_setup(folder)
    if setup.domain is None or setup.cells is None or setup.cells[1] != 1:
        return None
    xs, xe, _ys, _ye, zs, ze = setup.domain
    level = setup.ctrl.value("F 60")
    top = max(ze, level) if level is not None else ze
    return float(xe - xs), float(top - zs)


def pictures(folder: str | Path, recipe: Recipe, out: str | Path) -> tuple[list[Path], list[str]]:
    """The 3D view at the recipe's times as PNG in ``out``, with the time and the
    colour bars: (files, notes)."""
    from lagoonviz.render.legend_overlay import LegendOverlay
    from lagoonviz.render.movie import OffscreenView

    notes: list[str] = []
    session, view, scale = _case_session(Path(folder), recipe)
    notes += _output_times(session, Path(folder))
    outputs = session.data.timeline()[0]
    if not len(outputs):
        return [], ["no pictures: the run wrote no 3D output or free surface"]
    seconds = session.data.time_in_seconds()
    wanted = recipe.times
    if not seconds and any(str(t).strip().lower() != "end" for t in wanted):
        notes.append(
            "the times of the outputs are not known (no run log, no P 30 or P 182): only the "
            "last output is shown"
        )
        wanted = ["end"]
    times, late = picture_times(wanted, float(outputs[-1]), float(outputs[0]))
    if late:
        notes.append(
            f"no picture at {', '.join(f'{t:g}' for t in late)} s: the last output is at "
            f"{float(outputs[-1]):.4g} s"
        )
    if len(times) > MOST_PICTURES:
        notes.append(f"the first {MOST_PICTURES} of {len(times)} pictures")
        times = times[:MOST_PICTURES]
    screen = OffscreenView(session, recipe.pixels, recipe.style, view)
    overlay = LegendOverlay(session)
    digits = len(str(int(max(times, default=0.0))))
    written = []
    failed: list[str] = []
    for time in times:
        label = f"t{time:0{digits + 3}.2f}s" if seconds else f"output{round(time)}"
        try:
            _picture(screen, overlay, time, scale, Path(out) / f"view-{label}.png")
        except Exception as error:  # noqa: BLE001 (an output cut short: the others are shown)
            log.exception("picture at %s of %s", time, folder)
            failed.append(f"{time:.4g} s ({_why(error)})")
            continue
        written.append(Path(out) / f"view-{label}.png")
    if failed:
        notes.append(f"no picture at {', '.join(failed[:3])}" + " …" * (len(failed) > 3))
    return written, notes


def _picture(screen, overlay, time: float, scale: float, path: Path) -> None:
    from lagoonviz.render.offscreen import write_png

    write_png(path, _say_scale(overlay(screen.render(time), time), scale))


def _why(error: Exception) -> str:
    return str(error).strip().splitlines()[0][:200] if str(error).strip() else type(error).__name__


def _say_scale(image: np.ndarray, scale: float) -> np.ndarray:
    """``heights × 8`` in the upper right corner of a picture drawn higher than it is."""
    from PIL import Image, ImageDraw

    from lagoonviz.render.legend_overlay import _font

    if scale <= 1.0:
        return image
    picture = Image.fromarray(np.ascontiguousarray(image[..., :4], dtype=np.uint8), "RGBA")
    size = max(picture.height // 45, 9)
    ImageDraw.Draw(picture).text(
        (picture.width - 1.2 * size, 1.2 * size),
        f"heights × {scale:g}",
        fill=(28, 35, 48, 255),
        font=_font(size),
        anchor="ra",
    )
    return np.asarray(picture)


# ======================================================================== figures
def figures(result: Result, recipe: Recipe, out: str | Path) -> list[Path]:
    """The figures of an analysis into ``out``."""
    from lagoonviz.render.figure import FigureSpec, save_figure
    from lagoonviz.render.wave_figures import (
        harmonic_figure,
        long_wave_figure,
        reflection_figure,
        spectra_figure,
    )

    spec = FigureSpec.from_style("REEF3D", width_mm=140.0, dpi=200)
    made: list[tuple[str, object]] = []
    data = result.data
    curves = data.get("spectra") or []
    if recipe.spectra and curves:
        used = [g["name"] for g in result.gauges if g.get("used")]
        shown = [c for c in curves if c[0] in used] or curves
        pick = np.unique(np.linspace(0, len(shown) - 1, SPECTRA).round().astype(int))
        where = {g["name"]: g["x"] for g in result.gauges}
        lines = [(f"{shown[i][0]}, x = {where[shown[i][0]]:.4g} m", *shown[i][1:]) for i in pick]
        figure = spectra_figure(lines, spec, high=4.5 / result.period)
        if result.regular:  # the harmonics are far below the wave: a log axis
            ax = figure.axes[0]
            peak = max(float(np.nanmax(s)) for _n, _f, s in lines)
            if peak > 0:
                ax.set_yscale("log")
                ax.set_ylim(1e-7 * peak, 3.0 * peak)
        made.append(("spectra", figure))
    if recipe.reflection and result.reflection:
        if "reflection" in data:
            made.append(("reflection", reflection_figure(data["reflection"], spec)))
        elif 1 in data.get("harmonics", {}).get("fits", {}):
            kr = result.reflection.get("Kr")
            title = "no reflection given: see the notes"
            if kr is not None:
                spread = result.reflection.get("Kr_spread")
                title = f"$K_r$ = {kr:.3f}" + (f" ± {spread:.3f}" if spread is not None else "")
            titled = replace(spec, title=title)
            made.append(("reflection", harmonic_figure(data["harmonics"], 1, titled)))
    if recipe.spurious:
        if 2 in data.get("harmonics", {}).get("fits", {}):
            a_1 = abs(data["harmonics"]["fits"][1][0][0])
            free = result.spurious.get("free_2nd")
            title = "the waves do not explain the second harmonic: see the notes"
            if free is not None:
                title = f"free second harmonic {free:.1%} of the wave"
            titled = replace(spec, title=title)
            made.append(("spurious", harmonic_figure(data["harmonics"], 2, titled, a_1)))
        elif "long_waves" in data and result.spurious.get("free_long") is not None:
            title = f"free long waves {result.spurious['free_long']:.1%} of $H_s$"
            titled = replace(spec, title=title)
            made.append(("spurious", long_wave_figure(data["long_waves"], titled)))
    written = []
    for name, figure in made:
        path = Path(out) / f"{name}.{recipe.figures.lstrip('.')}"
        save_figure(figure, path, spec)
        written.append(path)
    return written


# ======================================================================== a case, all cases
def _clear(folder: Path) -> None:
    """Take away what the post-processing before wrote (the files its nwt.json lists):
    a picture of an earlier run must not stand beside this one's numbers."""
    try:
        files = json.loads((folder / RESULT_FILE).read_text(encoding="utf-8")).get("files", [])
    except (OSError, ValueError, AttributeError):
        return
    for name in [*files, RESULT_FILE]:
        path = folder / str(name)
        if path.parent == folder and path.is_file():
            path.unlink()


def post_process(
    folder: str | Path, recipe: Recipe | None = None, out: str | Path | None = None
) -> Result:
    """Analyse a case and write its numbers, figures and pictures into ``out``
    (default: its ``LAGOON_Post`` folder). What cannot be made is in the notes; raises
    ``ValueError`` when nothing at all could."""
    recipe = (recipe or Recipe()).check()
    folder = Path(folder).expanduser().resolve()
    if not (folder / "ctrl.txt").is_file():
        raise ValueError(f"{folder} has no ctrl.txt")
    out = Path(out).expanduser() if out else folder / POST_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    _clear(out)
    written: list[Path] = []
    if recipe.spectra or recipe.reflection or recipe.spurious:
        try:
            result = analyse(folder, recipe)
        except Exception as error:  # noqa: BLE001 (the pictures are made all the same)
            if not isinstance(error, ValueError):
                log.exception("the wave analysis of %s", folder)
            result = Result(str(folder), folder.name, notes=[f"no wave analysis: {_why(error)}"])
        try:
            written += figures(result, recipe, out)
        except Exception as error:  # noqa: BLE001 (the numbers are there)
            log.exception("the figures of %s", folder)
            result.notes.append(f"not all figures: {_why(error)}")
    else:
        result = Result(str(folder), folder.name)
    try:
        written += _flood(result, folder, recipe, out)
    except Exception as error:  # noqa: BLE001 (an output cut short: the others are made)
        log.exception("discharge and flood of %s", folder)
        result.notes.append(f"no discharge, no flooded land: {_why(error)}")
    if recipe.times:
        try:
            images, notes = pictures(folder, recipe, out)
            written += images
            result.notes += notes
        except Exception as error:  # noqa: BLE001 (no GPU, a session that does not fit ...)
            log.exception("the pictures of %s", folder)
            result.notes.append(f"no pictures: {_why(error)}")
    if not (written or result.gauges or result.flows or result.flood):
        raise ValueError("; ".join(result.notes) or "nothing to make")
    result.files = [p.name for p in written] + (["gauges.csv"] if result.gauges else [])
    write_result(result, out, recipe)
    return result


def _flood(result: Result, folder: Path, recipe: Recipe, out: Path) -> list[Path]:
    """Discharge, water balance and flooded land into ``result``; the files."""
    from lagoonviz.core import flood
    from lagoonviz.core.data.setup import read_setup
    from lagoonviz.render.flood_figures import flood_figures

    found = flood.work_out(folder, recipe, out)
    result.flows, result.flood = found.flows, found.flood
    if found and not result.waves and not flood.makes_waves(read_setup(folder)):
        # (that a river's run has no waves to analyse needs no saying)
        result.notes = [n for n in result.notes if not n.startswith("no wave analysis")]
    result.notes += found.notes
    written = list(found.files)
    try:
        written += [path for _name, path, _text in flood_figures(found, out, recipe.figures)]
    except Exception as error:  # noqa: BLE001 (the numbers are there)
        log.exception("the figures of %s", folder)
        result.notes.append(f"not all figures: {_why(error)}")
    return written


def case_folders(paths) -> list[Path]:
    """The case folders (with a ctrl.txt) of the paths given: each itself, or the
    folders in it."""
    found: list[Path] = []
    for given in paths:
        path = Path(given).expanduser().resolve()
        if (path / "ctrl.txt").is_file():
            found.append(path)
        elif path.is_dir():
            found += sorted(p for p in path.iterdir() if (p / "ctrl.txt").is_file())
    return list(dict.fromkeys(found))


def summary(result: Result) -> str:
    """A case's numbers in a line."""
    parts = []
    h, target = result.reflection.get("H_incident"), result.height
    if h:
        name = "H" if result.regular else "Hs"
        part = f"{name} {h:.4g} m"
        parts.append(part + (f" ({h / target:.1%} of the target)" if target > 0 else ""))
    kr = result.reflection.get("Kr")
    if kr is not None:
        spread = result.reflection.get("Kr_spread")
        parts.append(f"Kr {kr:.3f}" + (f" ± {spread:.3f}" if spread is not None else ""))
    free = result.spurious.get("free_2nd")
    if free is not None:
        parts.append(f"free 2nd harmonic {free:.1%}")
    free = result.spurious.get("free_long")
    if free is not None:
        parts.append(f"free long waves {free:.1%}")
    from lagoonviz.core.flood import in_words

    parts += in_words(result)
    return ", ".join(parts) or "no wave analysis"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lagoon-post",
        description="Wave spectra, reflection, spurious waves, discharge, water balance, flooded "
        "land and pictures of runs, and a table over them",
    )
    parser.add_argument("cases", nargs="+", help="case folders, or folders of case folders")
    parser.add_argument("--table", help="write a table with a row per case (CSV or .xlsx)")
    parser.add_argument(
        "--new",
        action="store_true",
        help="only the cases run, changed or asked for otherwise since the last time (the "
        "table has all of them)",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="so many cases at the same time (default 1)"
    )
    parser.add_argument("--recipe", help="settings from a JSON file (the options below go first)")
    parser.add_argument(
        "--skip",
        help="leave out, comma separated: spectra, reflection, spurious, discharge, flood, "
        "pictures",
    )
    parser.add_argument("--token", help=argparse.SUPPRESS)  # (the Run mode's: finds it again)
    waves = parser.add_argument_group("the wave analysis (default: worked out from ctrl.txt)")
    waves.add_argument("--from", dest="start", type=float, help="start of the time window [s]")
    waves.add_argument("--to", dest="end", type=float, help="end of the time window [s]")
    waves.add_argument("--gauges", help="gauges for reflection and spurious waves: P1,P2,P3")
    waves.add_argument("--depth", type=float, help="water depth at the gauges [m]")
    waves.add_argument("--waves", choices=["auto", "regular", "irregular"], help="kind of waves")
    waves.add_argument("--period", type=float, help="wave period, or Tp [s]")
    waves.add_argument("--height", type=float, help="target wave height, or Hs [m]")
    water = parser.add_argument_group("discharge and flooded land")
    water.add_argument(
        "--lines",
        metavar="CASE",
        help="the discharge lines and balanced areas placed in this case, for every case "
        "(default: each case's own)",
    )
    water.add_argument(
        "--balance", action="store_true", help="the water balance of the whole domain as well"
    )
    water.add_argument(
        "--flood",
        choices=["auto", "yes", "no"],
        help="the land that was flooded (default auto: of runs without waves)",
    )
    water.add_argument(
        "--gis", action="store_true", help="maps of the whole run as GeoTIFF and GeoPackage"
    )
    water.add_argument("--crs", help="their coordinate system, EPSG:25832 (default: the case's)")
    water.add_argument("--cell", type=float, help="their pixel [m] (default: the grid's)")
    water.add_argument("--depths", help="depths [m] the area under water is divided at: 0.5,1,2")
    looks = parser.add_argument_group("the pictures and figures")
    looks.add_argument(
        "--time", help='times to show, comma separated: seconds, "end", from:to:step (default end)'
    )
    looks.add_argument("--view", choices=VIEWS, help="default: a 2D flume from its side")
    looks.add_argument("--size", help="picture size, e.g. 1920x1080 (default 1600x900)")
    looks.add_argument("--style", help="look: studio, ocean, or a cinematic one (default studio)")
    looks.add_argument("--session", help="show every case as this saved session shows its case")
    looks.add_argument("--figures", choices=["png", "pdf", "svg"], help="format of the figures")
    args = parser.parse_args(argv)
    try:
        recipe = Recipe()
        if args.recipe:
            text = Path(args.recipe).expanduser().read_text(encoding="utf-8")
            recipe = Recipe.from_dict(json.loads(text))
        for name in (
            "start", "end", "depth", "waves", "period", "height",
            "view", "size", "style", "session", "figures", "flood", "crs", "cell",
        ):  # fmt: skip
            if getattr(args, name) is not None:
                setattr(recipe, name, getattr(args, name))
        if args.gauges:
            recipe.gauges = [g.strip() for g in args.gauges.split(",") if g.strip()]
        if args.lines:
            from lagoonviz.core.flood import lines_of

            recipe.flows = lines_of(args.lines)
            if not recipe.flows:
                raise ValueError(f"--lines {args.lines}: no discharge line or area placed there")
        recipe.balance, recipe.gis = recipe.balance or args.balance, recipe.gis or args.gis
        if args.depths:
            recipe.depths = [d.strip() for d in args.depths.split(",") if d.strip()]
        if args.time:
            recipe.times = [t.strip() for t in args.time.split(",") if t.strip()]
        for name in (args.skip or "").split(","):
            name = name.strip()
            if name == "pictures":
                recipe.times = []
            elif name in ("spectra", "reflection", "spurious"):
                setattr(recipe, name, False)
            elif name == "discharge":
                recipe.lines = recipe.balance = False
            elif name == "flood":
                recipe.flood, recipe.gis = "no", False
            elif name:
                known = "spectra, reflection, spurious, discharge, flood or pictures"
                raise ValueError(f"--skip {name}: {known}")
        recipe.check()
        if args.jobs < 1:
            raise ValueError("--jobs: 1 or more")
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    cases = case_folders(args.cases)
    if not cases:
        print("no case folder (with a ctrl.txt) there", file=sys.stderr)
        return 1
    kept = {c: r for c in cases if args.new and up_to_date(c, recipe) and (r := read_result(c))}
    if kept:
        print(f"{len(kept)} of {len(cases)} cases are up to date", flush=True)
    found, failed = dict(kept), 0
    for case, result, error in _all(
        [c for c in cases if c not in kept], recipe, min(args.jobs, len(cases))
    ):
        if result is None:
            failed += 1
            print(f"{case.name}: {error}", file=sys.stderr, flush=True)
            continue
        found[case] = result
        print(f"{case.name}: {summary(result)}", flush=True)
        for note in result.notes:
            print(f"    {note}", flush=True)
    if args.table and found:
        try:
            results = [found[c] for c in cases if c in found]
            path = write_table(results, args.table)
            print(f"wrote {path}")
            beside = flood_table(results, path)
            if beside != path and path.suffix.lower() != ".xlsx" and beside.is_file():
                if any(r.flows or r.flood for r in results):
                    print(f"wrote {beside}")
        except OSError as error:
            print(f"{args.table}: {error.strerror or error}", file=sys.stderr)
            return 1
    return 1 if failed else 0


def _one(case: Path, recipe: Recipe) -> tuple[Path, Result | None, str]:
    """A case, whatever happens to it: (case, result without its curves, what went wrong)."""
    try:
        result = post_process(case, recipe)
        result.data = {}
        return case, result, ""
    except Exception as error:  # noqa: BLE001 (the next cases are done all the same)
        if not isinstance(error, OSError | ValueError):
            log.exception("%s", case)
        return case, None, _why(error)


def _all(cases: list[Path], recipe: Recipe, jobs: int):
    """Every case post-processed, ``jobs`` at a time in processes of their own; as they
    get ready."""
    if jobs <= 1 or len(cases) < 2:
        for case in cases:
            yield _one(case, recipe)
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    left = list(cases)
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        waiting = {pool.submit(_one, case, recipe): case for case in cases}
        for ready in as_completed(waiting):
            try:
                case, result, error = ready.result()
            except BrokenProcessPool:  # (one was killed, and takes the others with it)
                continue
            left.remove(case)
            yield case, result, error
    for case in left:  # one by one, so that the one that does it is found
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            try:
                yield pool.submit(_one, case, recipe).result()
            except BrokenProcessPool:
                yield case, None, "its post-processing crashed or was killed (out of memory?)"


if __name__ == "__main__":
    sys.exit(main())
