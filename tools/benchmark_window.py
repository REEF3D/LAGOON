# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""How long LAGOON's window and its tools take with a case: open, select, change, move the
time, reload, change the mode; then statistics, gauges, a section and the map exports, with
the memory they take. For before and after a change::

    python tools/benchmark_large.py make /tmp/large --nx 2500 --ny 1600
    python tools/benchmark_window.py /tmp/large/Large.lagoon
    python tools/benchmark_window.py ~/runs/harbour --tools --profile reload

No 3D view is drawn (that is the graphics card's; Help > Record a performance report shows
it in use). ``--tools`` writes LAGOON_* folders into the case, as the tools do.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path


def peak_mb() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1 << 20) if sys.platform == "darwin" else peak / 1024)


class Clock:
    def __init__(self, app, profile: str) -> None:
        self.app, self.profile = app, profile

    def __call__(self, label: str, action, times: int = 1):
        """``action(k)`` so many times, and the window's events after each."""
        profiler = cProfile.Profile() if self.profile and self.profile in label else None
        took, result = [], None
        for k in range(times):
            start = time.perf_counter()
            if profiler:
                profiler.enable()
            result = action(k)
            self.app.processEvents()
            if profiler:
                profiler.disable()
            took.append(1000 * (time.perf_counter() - start))
        print(
            f"{label:32s} {statistics.median(took):9.1f} ms   most {max(took):9.1f} ms"
            f"   peak {peak_mb():6d} MB",
            flush=True,
        )
        if profiler:
            text = io.StringIO()
            pstats.Stats(profiler, stream=text).sort_stats("cumulative").print_stats(40)
            print("\n".join(line[:140] for line in text.getvalue().split("\n")[6:]))
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case", type=Path)
    parser.add_argument("--tools", action="store_true", help="also statistics, gauges, exports")
    parser.add_argument("--profile", default="", help="show where a step (its label) spends it")
    args = parser.parse_args()
    os.environ.setdefault("LAGOON_NO_GPU", "1")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    work = tempfile.mkdtemp(prefix="lagoon-benchmark-")
    os.environ["LAGOON_RUNS"] = os.path.join(work, "runs.json")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from lagoonviz.core import Session
    from lagoonviz.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    clock = Clock(app, args.profile)
    settings = QSettings(os.path.join(work, "settings.ini"), QSettings.IniFormat)
    window = clock("window", lambda _k: MainWindow(Session(), settings=settings))
    window.ask_before_discard = False
    window.show()
    session = window.session
    clock("open", lambda _k: window.open_case(str(args.case.expanduser())))
    times = session.data.timeline()[0]
    ids = [i.id for i in session.scene]
    water = next((i.id for i in session.scene if i.kind == "free_surface"), None)
    clock("set time", lambda k: session.set_time(float(times[7 * k % len(times)])), 20)
    clock("select items", lambda k: window.scene_tree.select(ids[k % len(ids)]), len(ids))
    if water:
        clock("opacity", lambda k: session.set_property(water, "opacity", 1 - 0.01 * k), 10)
    clock("reload", lambda _k: window.reload_cases(), 3)
    for mode in ("setup", "results", "run", "results"):
        clock(f"mode {mode}", lambda _k, mode=mode: window.set_mode(mode))
    clock("follow, nothing new", lambda _k: window._check_for_new_output(), 5)
    if args.tools and water:
        from lagoonviz.core.sampling import extent

        x0, x1, y0, y1 = extent(session.data.dataset(water))
        box = session.data.origin(water).written_box((x0, x1, y0, y1))

        def at(u, v):
            return box[0] + u * (box[1] - box[0]), box[2] + v * (box[3] - box[2])

        clock("statistics", lambda _k: session.add_statistics())
        clock("5 gauges", lambda _k: session.add_gauges([at(0.2 * k + 0.1, 0.4) for k in range(5)]))
        clock("section", lambda _k: session.add_section([at(0.1, 0.1), at(0.9, 0.9)]))
        if session.georef() is not None:
            for ending in (".tif", ".kmz", ".geojson"):
                target = os.path.join(work, f"map{ending}")
                clock(f"map {ending}", lambda _k, t=target: session.export_map(t, water))
    window.close()


if __name__ == "__main__":
    main()
