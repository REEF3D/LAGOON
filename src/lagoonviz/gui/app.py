# SPDX-License-Identifier: GPL-3.0-or-later
"""Application entry point: ``lagoon [session file | case folder | output file]``."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from pathlib import Path

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

import lagoonviz
from lagoonviz.core import Session
from lagoonviz.core.remote import is_remote
from lagoonviz.gui import gc_guard
from lagoonviz.gui.macos import bring_forward, set_app_name
from lagoonviz.gui.main_window import MainWindow
from lagoonviz.gui.resources import app_icon_path
from lagoonviz.gui.theme import DEFAULT_THEME, apply_theme


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="lagoon", description="LAGOON desktop application")
    parser.add_argument(
        "path",
        nargs="?",
        help="session file, REEF3D case folder or output file to open (ssh://user@host/folder: "
        "a case on another computer)",
    )
    parser.add_argument(
        "--dev-remote",
        metavar="DIR",
        help="developer testing: take screenshots and simple actions from DIR/request.json",
    )
    parser.add_argument("--version", action="version", version=f"LAGOON {lagoonviz.__version__}")
    args = parser.parse_args(argv)
    setup_logging()

    set_app_name("LAGOON")  # before Qt starts: the macOS menu bar reads it once
    app = QApplication.instance() or QApplication(["LAGOON"])
    app.setApplicationName("LAGOON")
    app.setOrganizationName("REEF3D")
    app.setApplicationVersion(lagoonviz.__version__)
    app.setWindowIcon(QIcon(str(app_icon_path())))
    apply_theme(app, str(QSettings().value("view/theme", DEFAULT_THEME)))
    # loader threads must not run the garbage collector while the GUI thread deletes
    # widgets (a segmentation fault in SbkObject_tp_traverse)
    gc_guard.install(app)

    window = MainWindow(Session())
    window.show()
    bring_forward()  # macOS, started from Terminal: a menu bar, a Dock icon, no App Nap
    if args.dev_remote:
        from lagoonviz.gui.devremote import DevRemote

        window.dev_remote = DevRemote(window, args.dev_remote)
    if args.path:
        path = Path(args.path).expanduser()
        if is_remote(args.path):  # ssh://user@host/folder
            window.open_remote(args.path)
        elif path.suffix == ".lagoon-session":
            window.open_session(path)
        else:
            window.open_case(path)
    elif not args.dev_remote:
        window.offer_first_run()
    _quit_on_ctrl_c(app, window)
    try:
        return app.exec()
    finally:
        from lagoonviz.core.data import cutters

        cutters.shutdown()  # the processes cutting iso-surfaces end with the window


def _quit_on_ctrl_c(app: QApplication, window: MainWindow) -> None:
    """Ctrl+C in the terminal closes LAGOON properly.

    The render canvas library installs its own handler, which closes only the 3D
    view and leaves the window (and the terminal) waiting. It does so when its loop
    starts, after this function has run, so the timer that wakes Python regularly
    (for the signal to be seen while Qt is idle) also puts this handler back.
    """

    def stop(*_args) -> None:
        window.ask_before_discard = False
        window.close()
        app.quit()

    def keep() -> None:
        if signal.getsignal(signal.SIGINT) is not stop:
            signal.signal(signal.SIGINT, stop)

    keep()
    app._signal_timer = QTimer()  # kept on the app so it lives as long
    app._signal_timer.timeout.connect(keep)
    app._signal_timer.start(250)


def log_file() -> Path:
    """Where LAGOON's log goes when ``LAGOON_LOG`` names no file: the user's log folder
    (macOS: ~/Library/Logs/LAGOON/lagoon.log; elsewhere ~/.cache/lagoon/lagoon.log)."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "LAGOON" / "lagoon.log"
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "LAGOON" / "lagoon.log"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "lagoon" / "lagoon.log"


def setup_logging() -> None:
    """Log to stderr, and to a file: the one in ``LAGOON_LOG``, else :func:`log_file`,
    the run before kept beside it (``lagoon-previous.log``), so a crash leaves its
    trace there (started from the Dock, stderr goes nowhere)."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    target = os.environ.get("LAGOON_LOG")
    if not target:
        try:
            path = log_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                path.replace(path.with_name("lagoon-previous.log"))
            target = str(path)
        except OSError:
            target = None
    if target:
        try:
            handlers.append(logging.FileHandler(target, mode="w", encoding="utf-8"))
        except OSError:
            target = None
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    logging.getLogger("lagoon").info("LAGOON %s, Python %s", lagoonviz.__version__, sys.version)
    trace_crashes(target)


def trace_crashes(target: str | None) -> None:
    """Leave a trace of a crash in the log: Python errors no window caught (Qt only
    prints them), and the threads' stacks when the process itself dies (a segfault
    in a library, an abort)."""
    import faulthandler

    log = logging.getLogger("lagoon")

    def logged(kind, value, tb) -> None:
        log.error("unexpected error", exc_info=(kind, value, tb))

    sys.excepthook = logged
    try:
        # kept open for as long as LAGOON runs: faulthandler writes to it at the end
        stream = open(target, "a", encoding="utf-8") if target else sys.stderr  # noqa: SIM115
        faulthandler.enable(stream, all_threads=True)
        trace_crashes.stream = stream
    except (OSError, ValueError, AttributeError):
        pass


if __name__ == "__main__":
    raise SystemExit(main())
