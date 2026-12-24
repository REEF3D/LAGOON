# SPDX-License-Identifier: GPL-3.0-or-later
"""File → Export animation: film the current view, off screen, into an MP4.

Two renderers: LAGOON's own (fast, the frames as the 3D view draws them) and
Blender's Cycles (path traced, minutes per frame; ``lagoonviz.render.pathtrace``),
which runs in the background while the dialog shows how far it is.
"""

from __future__ import annotations

import logging
import os
import threading
import time as time_module
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import Session
from lagoonviz.core.foam import DEFAULT_WHITE_WATER, WHITE_WATER_AMOUNTS
from lagoonviz.core.playback import span
from lagoonviz.core.smooth import advice, why_not

log = logging.getLogger("lagoon.gui")

SIZES = {
    "HD 1280 × 720": (1280, 720),
    "Full HD 1920 × 1080": (1920, 1080),
    "QHD 2560 × 1440": (2560, 1440),
    "4K 3840 × 2160": (3840, 2160),
}


def view_sizes(viewport_size) -> list[tuple[str, tuple[int, int]]]:
    """Film sizes with the 3D view's shape, so the film frames exactly what it shows:
    Full HD, HD and 4K widths (even sizes, as H.264 needs)."""
    width, height = (max(int(v), 1) for v in viewport_size)
    sizes = []
    for name, target in (("Full HD", 1920), ("HD", 1280), ("4K", 3840)):
        w = target
        h = max(2, round(target * height / width / 2) * 2)
        sizes.append((f"As the 3D view, {name} width: {w} × {h}", (w, h)))
    return sizes


def white_water_setting(window) -> str:
    """How much white water path-traced renders show: the window's setting (View →
    White water in Cycles, or the last film's), "medium" by default."""
    settings = getattr(window, "settings", None)
    name = str(settings.value(WHITE_WATER_KEY, DEFAULT_WHITE_WATER)) if settings else ""
    return name if name in WHITE_WATER_AMOUNTS else DEFAULT_WHITE_WATER


#: the window setting of the white water in Cycles renders
WHITE_WATER_KEY = "render/white_water"


def set_white_water(window, name: str) -> None:
    """Keep the white water chosen, and tick it in View → White water in Cycles."""
    settings = getattr(window, "settings", None)
    if settings is not None:
        settings.setValue(WHITE_WATER_KEY, name)
    for key, action in getattr(window, "white_water_actions", {}).items():
        action.setChecked(key == name)


class ExportAnimationDialog(QDialog):
    """Where to, how big, which part of the run, a picture per output or a smooth film
    (:mod:`lagoonviz.core.smooth`), how fast."""

    def __init__(self, parent: QWidget, session: Session, folder: str, viewport_size) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export animation")
        self.session = session
        steps = session.data.timeline()[1]
        first = int(steps[0]) if len(steps) else 0
        last = int(steps[-1]) if len(steps) else 0
        form = self.form = QFormLayout(self)

        self.path = QLineEdit(str(Path(folder) / "lagoon_animation.mp4"))
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        holder = QWidget()
        holder.setLayout(row)
        form.addRow("File", holder)

        self.size = QComboBox()
        # the film shows what the 3D view shows: same shape (a different shape shows
        # more at the sides or above and below), Full HD width by default
        for label, value in view_sizes(viewport_size):
            self.size.addItem(label, value)
        for label, value in SIZES.items():
            self.size.addItem(f"{label} (16:9: other framing unless the view is 16:9)", value)
        self.size.setCurrentIndex(0)
        form.addRow("Size", self.size)

        self.start = QSpinBox()
        self.end = QSpinBox()
        for spin in (self.start, self.end):
            # the frame numbers the timeline shows; a number outside goes to the
            # nearest frame there is (Qt's default put the old number back)
            spin.setRange(first, last)
            spin.setCorrectionMode(QSpinBox.CorrectToNearestValue)
            spin.setKeyboardTracking(False)
            spin.setToolTip(f"Frames {first} to {last}, as numbered on the timeline")
        self.start.setValue(first)
        self.end.setValue(last)
        played = session.scene.play_range
        if played is not None and len(steps):  # the timeline's play range
            times = np.asarray(session.data.timeline()[0], float)
            self.start.setValue(int(steps[int(np.abs(times - played[0]).argmin())]))
            self.end.setValue(int(steps[int(np.abs(times - played[1]).argmin())]))
        # the first frame never after the last
        self.start.valueChanged.connect(lambda v: self.end.setValue(max(self.end.value(), v)))
        self.end.valueChanged.connect(lambda v: self.start.setValue(min(self.start.value(), v)))
        self.part = QLabel()  # the same in seconds
        outputs = QHBoxLayout()
        outputs.setContentsMargins(0, 0, 0, 0)
        for text, widget in (("from", self.start), ("to", self.end)):
            outputs.addWidget(QLabel(text))
            outputs.addWidget(widget)
        outputs.addWidget(self.part, 1)
        form.addRow("Part of the run", _row(outputs))

        # a picture per output, or a film at a speed whatever their interval
        times, _, unit = session.data.timeline()
        self.by_output = QRadioButton("One picture per output")
        self.by_output.setToolTip("REEF3D's outputs one after the other, as many a second as below")
        self.smooth = QRadioButton("Smooth: also draw the motion between the outputs")
        self.smooth.setToolTip(
            "The film runs at a speed of your choice, whatever the interval of the outputs. "
            "Between two of them the water goes on by REEF3D's velocity, boats and stones on "
            "their way. These pictures are drawn, not computed: values and plots stay with "
            "the outputs."
        )
        self._motion = QButtonGroup(self)
        motion = QVBoxLayout()
        motion.setContentsMargins(0, 0, 0, 0)
        for button in (self.by_output, self.smooth):
            self._motion.addButton(button)
            motion.addWidget(button)
        form.addRow("Motion", _row(motion))

        from lagoonviz.gui.smooth import SpeedChoice
        from lagoonviz.render.movie import film_speed

        self._fit = film_speed(session)
        self.speed = SpeedChoice(self._fit)
        self.speed.setToolTip(
            "How fast the film shows what happens: at the real speed a wave of 8 s takes 8 s "
            "of video"
        )
        form.addRow("Speed", self.speed)
        self.length = QDoubleSpinBox()
        self.length.setRange(0.1, 360_000.0)
        self.length.setDecimals(1)
        self.length.setSuffix(" s of video")
        self.length.setKeyboardTracking(False)
        self.length.setToolTip("How long the film gets; type a length and the speed follows")
        self.length.valueChanged.connect(self._on_length)
        form.addRow("Length", self.length)
        self.every = QSpinBox()
        self.every.setRange(1, 1000)
        self.every.setPrefix("every ")
        self.every.setSpecialValueText("all")
        self.every.setToolTip("All of them, or every second, third, ... to make the film shorter")
        form.addRow("Outputs", self.every)

        self._why_not = why_not(session)
        self._advice = [] if self._why_not else advice(session)
        self._smooth_wanted = False
        self.by_output.setChecked(True)
        timeline = getattr(parent, "timeline", None)  # as it plays in the window
        last = getattr(parent, "last_film", None) or {}  # or as the last film of this run
        if timeline is not None and getattr(timeline, "smooth", False):
            self._smooth_wanted = True
            self.speed.setValue(timeline.speed.value())
        elif last.get("smooth") and last.get("fit") == self._fit:
            self._smooth_wanted = True
            self.speed.setValue(last["smooth"])
        self.smooth.setChecked(self._smooth_wanted and not self._why_not)
        self.smooth.toggled.connect(self._on_smooth)

        self.fps = QDoubleSpinBox()
        self.fps.setRange(1, 120)
        self.fps.setDecimals(0)
        self.fps.setValue(last.get("fps", 25))
        self.fps.setToolTip("25 or 30 look smooth; 50 or 60 for fast motion")
        form.addRow("Pictures per second", self.fps)
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setObjectName("filmNotes")
        form.addRow("", self.notes)

        self.shots = QCheckBox()
        self.shots.setToolTip(
            "The film is made of the shots of View → Shots, one after the other, each with its "
            "own camera, part of the run and speed"
        )
        self.shots.setEnabled(bool(session.scene.shots))
        self.shots.setChecked(bool(session.scene.shots))
        count = len(session.scene.shots)
        self.shots.setText(
            f"The {count} shots of View → Shots" if count > 1 else "The shots of View → Shots"
        )
        self.shots.toggled.connect(lambda _: self._on_engine())
        form.addRow("Cameras", self.shots)

        self.overlay = QCheckBox("Time and colour bars")
        self.overlay.setChecked(True)
        self.legend_button = QPushButton("Legend…")
        self.legend_button.setToolTip("Where the time and the colour bars go, and their look")
        self.legend_button.clicked.connect(self._legend)
        shown = QHBoxLayout()
        shown.setContentsMargins(0, 0, 0, 0)
        shown.addWidget(self.overlay)
        shown.addWidget(self.legend_button)
        shown.addStretch(1)
        holder = QWidget()
        holder.setLayout(shown)
        form.addRow("Show", holder)

        from lagoonviz.render.pathtrace import find_blender

        self.blender = find_blender()
        self.engine = QComboBox()
        self.engine.addItem("LAGOON (fast, as the 3D view draws it)", "pygfx")
        self.engine.addItem("Blender Cycles (path traced, slow)", "cycles")
        self.engine.setToolTip(
            "Cycles traces the light: reflections, refraction through the water, soft "
            "shadows. In the look of the 3D view if it is a cinematic one, else open ocean."
        )
        form.addRow("Renderer", self.engine)
        self.samples = QSpinBox()
        self.samples.setRange(4, 4096)
        self.samples.setValue(64)
        self.samples.setToolTip("Samples per pixel: more is less noisy and slower")
        self.blender_label = QLabel(
            f"Blender: {self.blender}"
            if self.blender
            else "Blender not found: install it from blender.org (4.2 or newer), "
            "or set LAGOON_BLENDER"
        )
        self.blender_label.setWordWrap(True)
        self.foam = QComboBox()
        for name in WHITE_WATER_AMOUNTS:
            self.foam.addItem(name, name)
        self.foam.setCurrentIndex(max(self.foam.findData(white_water_setting(parent)), 0))
        self.foam.setToolTip(
            "White water where the surface breaks: spray off the crests, foam drifting "
            "on the surface, bubbles under it (from the free surface's velocity); also "
            "View → White water in Cycles"
        )
        cycles = QHBoxLayout()
        cycles.addWidget(QLabel("samples"))
        cycles.addWidget(self.samples)
        cycles.addWidget(QLabel("white water"))
        cycles.addWidget(self.foam)
        cycles.addStretch(1)
        with_blender = QVBoxLayout()
        with_blender.addLayout(cycles)
        with_blender.addWidget(self.blender_label)
        self.cycles_row = _row(with_blender)
        form.addRow("", self.cycles_row)
        self.engine.currentIndexChanged.connect(lambda _: self._on_engine())

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        form.addRow("Film", self.summary)
        self._on_engine()
        for spin in (self.start, self.end, self.every):
            spin.valueChanged.connect(self._update_summary)
        self.fps.valueChanged.connect(self._update_summary)
        self.speed.valueChanged.connect(self._update_summary)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Export")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self._on_engine()

    def _on_engine(self) -> None:
        cycles = self.engine.currentData() == "cycles"
        self.form.setRowVisible(self.cycles_row, cycles)
        self.overlay.setEnabled(not cycles)  # Cycles films show the scene alone
        self.legend_button.setVisible(not cycles)
        self.form.setRowVisible(self.shots, not cycles and bool(self.session.scene.shots))
        shots = self.of_shots
        for widget in (self.start, self.end):
            widget.setEnabled(not shots)
        # Cycles draws the outputs alone; back to LAGOON's own renderer, the choice is back
        can = not (cycles or shots or self._why_not)
        self.by_output.setEnabled(not shots)
        self.smooth.setEnabled(can)
        smooth = shots or (self._smooth_wanted and not (cycles or self._why_not))
        with QSignalBlocker(self.smooth), QSignalBlocker(self.by_output):
            (self.smooth if smooth else self.by_output).setChecked(True)
        for widget, shown in (
            (self.speed, self.is_smooth),
            (self.length, self.is_smooth),
            (self.every, not smooth),
        ):
            self.form.setRowVisible(widget, shown)
        self._update_summary()
        if self.isVisible():  # as high as its rows need
            self.resize(self.width(), max(self.sizeHint().height(), self.minimumHeight()))

    def _on_smooth(self, on: bool) -> None:
        self._smooth_wanted = on
        self._on_engine()

    def _on_length(self, seconds: float) -> None:
        """A length typed: the speed that gives it."""
        from lagoonviz.render.movie import smooth_count

        first, last = self._part()
        step = (last - first) / 10_000 or 1.0  # (the time filmed, without what is missing)
        filmed = smooth_count(self.session, self.start.value(), self.end.value(), 1.0, step) * step
        fps = max(self.fps.value(), 1)
        self.speed.setValue(max(filmed / max(seconds - 1 / fps, 1 / fps), 0.001))
        self._update_summary()

    def _allow_export(self) -> None:
        buttons = self.findChild(QDialogButtonBox)
        if buttons is not None:
            cycles = self.engine.currentData() == "cycles"
            able = bool(self.blender) if cycles else not self._too_many()
            buttons.button(QDialogButtonBox.Ok).setEnabled(able)

    def _smooth_count(self) -> int:
        from lagoonviz.render.movie import smooth_count

        fps = max(self.fps.value(), 1)
        return smooth_count(
            self.session, self.start.value(), self.end.value(), fps, self.speed.value()
        )

    def _too_many(self) -> bool:
        from lagoonviz.render.movie import MOST_PICTURES

        return self.is_smooth and self._smooth_count() > MOST_PICTURES

    def _legend(self) -> None:
        """The legend layout, over this dialog (it takes the input while it is open)."""
        from lagoonviz.gui.legend_dialog import LegendDialog

        LegendDialog(self, self.session).exec()

    def _browse(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export animation", self.path.text(), "MP4 video (*.mp4)"
        )
        if path:
            self.path.setText(path if Path(path).suffix else path + ".mp4")

    @property
    def is_smooth(self) -> bool:
        """A smooth film at :attr:`speed` (a film of shots has the shots' speeds)."""
        return self.smooth.isChecked() and not self.of_shots

    @property
    def of_shots(self) -> bool:
        return self.shots.isChecked() and self.engine.currentData() != "cycles"

    def _update_summary(self) -> None:
        self._allow_export()
        fps = max(self.fps.value(), 1)
        first, last = self._part()
        in_seconds = self.session.data.time_in_seconds()
        self.part.setText(f"{first:.4g} s to {last:.4g} s" if in_seconds else "")
        self._show_notes()
        if self.of_shots:
            from lagoonviz.core.shots import seconds

            shots = self.session.scene.shots
            long = sum(seconds(s) for s in shots)
            count = f"{len(shots)} shots" if len(shots) > 1 else "1 shot"
            self.summary.setText(f"{span(long)} of video: {count}, {round(long * fps)} pictures")
            return
        if self.is_smooth:
            pictures = self._smooth_count()
            with QSignalBlocker(self.length):
                self.length.setValue(pictures / fps)
            text = f"{span(pictures / fps)} of video: {pictures} pictures"
            if self._too_many():
                text += f", too many. {self._fit:g} × the real speed suits this run"
            else:
                text += f" from {self._outputs()} outputs"
            self.summary.setText(text)
            return
        pictures = len(range(self.start.value(), self.end.value() + 1, self.every.value()))
        text = f"{span(pictures / fps)} of video: {pictures} pictures"
        if in_seconds and pictures > 1:
            text += f", {float(f'{(last - first) * fps / (pictures - 1):.2g}'):g} × the real speed"
        self.summary.setText(text)

    def _outputs(self) -> int:
        """How many outputs the part filmed has."""
        steps = self.session.data.timeline()[1]
        return int(((steps >= self.start.value()) & (steps <= self.end.value())).sum())

    def _part(self) -> tuple[float, float]:
        """The times of the first and the last output filmed."""
        times, steps, _ = self.session.data.timeline()
        if not len(steps):
            return 0.0, 0.0
        found = np.searchsorted(steps, (self.start.value(), self.end.value()))
        first, last = np.clip(found, 0, len(steps) - 1)
        return float(times[first]), float(times[last])

    def _show_notes(self) -> None:
        """What to know about the choice made, before the film is drawn."""
        cycles = self.engine.currentData() == "cycles"
        if self.of_shots:
            notes = ["Smooth, each shot at its own speed: View → Shots."]
        elif cycles:
            notes = ["Blender Cycles films have one picture per output."]
        elif self._why_not:
            notes = [f"No smooth film here: {self._why_not}."]
        else:
            notes = self._advice if self.is_smooth else []
        self.notes.setText("\n".join(notes))
        self.form.setRowVisible(self.notes, bool(notes))

    def settings(self) -> dict:
        return {
            "path": self.path.text(),
            "size": self.size.currentData(),
            "start": self.start.value(),
            "end": self.end.value(),
            "every": 1 if self.is_smooth else self.every.value(),
            "fps": self.fps.value(),
            "smooth": self.speed.value() if self.is_smooth else None,
            "shots": self.of_shots,
            "overlay": self.overlay.isChecked() and self.overlay.isEnabled(),
            "engine": self.engine.currentData(),
            "samples": self.samples.value(),
            "foam": self.foam.currentData(),
        }


def _row(layout) -> QWidget:
    """A layout as one field of a form."""
    layout.setContentsMargins(0, 0, 0, 0)
    holder = QWidget()
    holder.setLayout(layout)
    return holder


def make_overlay(session: Session, look: str | None = None):
    """The time and the colour bars on the frames, as the session's legend layout
    puts them (View → Legend…)."""
    from lagoonviz.render.legend_overlay import LegendOverlay

    return LegendOverlay(session, look)


def movie_folder(session: Session | None) -> Path:
    """Where films go by default: next to the case if that folder is writable,
    otherwise ~/Movies (or home)."""
    if session is not None:
        for item in session.scene:
            if item.kind == "case" and item.properties.get("path"):
                case = Path(str(item.properties["path"])).expanduser()
                folder = case if case.is_dir() else case.parent
                if os.access(folder, os.W_OK):
                    return folder
    movies = Path.home() / "Movies"
    return movies if movies.is_dir() else Path.home()


def export_animation(window) -> str | None:
    """Ask for the settings, film, and report. Returns the written path."""
    from lagoonviz.render.movie import frame_times, movie_available, smooth_times, write_movie

    session = window.session
    if session.data.n_frames() == 0:
        QMessageBox.information(window, "Export animation", "Open a case with output first.")
        return None
    viewport = window.viewport
    canvas = getattr(viewport, "canvas", viewport)
    size = (canvas.width(), canvas.height())
    dialog = ExportAnimationDialog(window, session, str(movie_folder(session)), size)
    if dialog.exec() != QDialog.Accepted:
        return None
    settings = dialog.settings()
    window.last_film = {"smooth": settings["smooth"], "fps": settings["fps"], "fit": dialog._fit}
    if settings.get("engine") == "cycles":  # remembered for the next film or still
        set_white_water(window, settings["foam"])
    path = Path(settings["path"]).expanduser()
    if path.suffix.lower() not in (".mp4", ".mov", ".m4v"):
        path = path.with_suffix(".mp4")
    folder = path.parent
    if not folder.is_dir() or not os.access(folder, os.W_OK):
        QMessageBox.warning(
            window,
            "Export animation",
            f"Cannot write to {folder}.\nChoose a folder of yours, e.g. {movie_folder(None)}.",
        )
        return None
    if not movie_available():
        QMessageBox.warning(
            window,
            "Export animation",
            "MP4 needs the imageio-ffmpeg package; run setup_lagoon.command again.\n"
            f"Writing PNG frames to {path.with_suffix('')} instead.",
        )
    # film what the 3D view shows now: its camera and its look
    if hasattr(viewport, "view"):
        session.set_camera(viewport.view.camera_state())
    style = getattr(getattr(viewport, "view", None), "style_name", "studio")
    window.timeline.play_button.setChecked(False)
    start, end, speed = settings["start"], settings["end"], settings.get("smooth")
    if settings.get("shots"):
        from lagoonviz.core.shots import plan

        times = [p.time for p in plan(session.scene.shots, settings["fps"])]
    elif speed:
        times = smooth_times(session, start, end, settings["fps"], speed)
    else:
        times = frame_times(session, start, end, settings["every"])
    keep_time = session.scene.time
    progress = QProgressDialog("Drawing the film…", "Stop", 0, len(times), window)
    progress.setWindowTitle("Export animation")
    progress.setWindowModality(Qt.WindowModal)
    progress.setMinimumDuration(0)

    began = time_module.monotonic()

    def report(done: int, total: int) -> bool:
        progress.setValue(done)
        spent = time_module.monotonic() - began
        left = f", about {_duration(spent / done * (total - done))} left" if spent > 5 else ""
        progress.setLabelText(f"Picture {done} of {total}{left}…")
        QApplication.processEvents()
        return not progress.wasCanceled()

    if settings["engine"] == "cycles":
        progress.setLabelText("Handing the scene to Blender…")
        written = _path_trace(session, path, times, settings, style, progress, dialog.blender)
        session.set_time(keep_time)
        progress.close()
        if written is None:
            return None
        _record_film(session, path, settings, style)
        window.statusBar().showMessage(f"Path traced animation saved to {written}", 30000)
        return str(written)
    try:
        written = write_movie(
            session,
            path,
            times,
            settings["size"],
            settings["fps"],
            style,
            overlay=make_overlay(session, style) if settings["overlay"] else None,
            progress=report,
            smooth=bool(speed),
            shots=bool(settings.get("shots")),
        )
    except Exception as error:  # noqa: BLE001 (report, keep the window)
        log.error("export failed:\n%s", traceback.format_exc())
        progress.close()
        QMessageBox.warning(window, "Export animation", f"The export failed:\n{error}")
        return None
    finally:
        session.set_time(keep_time)
    progress.close()
    _record_film(session, path, settings, style)
    from lagoonviz.render.movie import film_summary

    summary = film_summary()
    note = session.data.between_note() if speed else ""
    if note:
        summary += f". {note}"
    log.info("animation saved to %s: %s", written, summary)
    window.statusBar().showMessage(f"Animation saved to {written}: {summary}", 30000)
    return str(written)


def _record_film(session: Session, path: Path, settings: dict, style: str) -> None:
    """The film in the session's script."""
    try:
        from lagoonviz.render.script import film_code

        session.record_output(
            film_code(
                path,
                start=settings["start"],
                end=settings["end"],
                every=settings["every"],
                smooth=settings.get("smooth"),
                size=settings["size"],
                fps=settings["fps"],
                style=style,
                camera=session.scene.camera,
                plan=(session.scene.plan_view, session.scene.plan_side),
                overlay=bool(settings["overlay"]),
                engine=settings.get("engine", "pygfx"),
                samples=settings.get("samples", 64),
                foam=settings.get("foam", True),
                shots=bool(settings.get("shots")),
            )
        )
    except Exception:  # noqa: BLE001 (the film is written; only the script misses it)
        log.warning("film not recorded for the script:\n%s", traceback.format_exc())


def _path_trace(
    session, path, times, settings, style, progress, blender, title: str = "Export animation"
) -> Path | None:
    """Path trace with Blender: the scene is written here (it reads the session),
    Blender renders in a background thread while the dialog shows the frames done
    and the time left. Stop ends Blender; the frames done are kept, and exporting
    again goes on from them (frames whose data, camera and settings are unchanged).
    Also File → Export image's still (``title``; ``settings["dpi"]``: its print
    resolution)."""
    from lagoonviz.render.pathtrace import blender_progress, export_scene, finish, work_folder

    work = work_folder(path)

    def prepared(done: int, total: int) -> bool:
        progress.setMaximum(max(total, 1))
        progress.setValue(done)
        progress.setLabelText(f"Handing the scene to Blender: frame {done} of {total}…")
        QApplication.processEvents()
        return not progress.wasCanceled()

    def preparing(text: str) -> None:  # what is being made before a frame is written
        progress.setLabelText(f"Handing the scene to Blender: {text}…")
        QApplication.processEvents()

    try:
        export_scene(
            session,
            work,
            times,
            settings["size"],
            style,
            settings["samples"],
            prepared,
            foam=settings.get("foam", True),
            status=preparing,
        )
    except Exception as error:  # noqa: BLE001 (report, keep the window)
        log.error("path tracing export failed:\n%s", traceback.format_exc())
        QMessageBox.warning(progress.parentWidget(), title, f"Failed:\n{error}")
        return None
    if progress.wasCanceled():
        return None
    progress.setValue(0)
    state: dict = {"done": 0, "total": len(times), "result": None, "error": None, "now": ""}

    def heard(line: str) -> None:
        text = blender_progress(line)
        if text:
            state["now"] = text

    stop = threading.Event()

    def report(done: int, total: int) -> bool:
        state["done"], state["total"] = done, total
        return not stop.is_set()

    def run() -> None:
        try:
            state["result"] = finish(
                work,
                path,
                settings["fps"],
                blender,
                report,
                resume=True,
                cancel=stop.is_set,
                status=heard,
                dpi=settings.get("dpi"),
            )
        except Exception as error:  # noqa: BLE001 (reported below)
            log.error("path tracing failed:\n%s", traceback.format_exc())
            state["error"] = error

    worker = threading.Thread(target=run, daemon=True, name="lagoon-path-trace")
    started = time_module.monotonic()
    worker.start()
    while worker.is_alive():
        done, total = state["done"], state["total"]
        progress.setMaximum(max(total, 1))
        progress.setValue(done)
        elapsed = time_module.monotonic() - started
        left = f", about {_duration(elapsed / done * (total - done))} left" if done else ""
        now = f"\n{state['now']}" if state["now"] else "\nstarting Blender…"
        progress.setLabelText(
            f"Blender Cycles: frame {done} of {total} done{left}{now}\n"
            f"(Blender's log: {work / 'blender.log'})"
        )
        QApplication.processEvents()
        if progress.wasCanceled():
            stop.set()
        worker.join(0.1)
    if state["error"] is not None and not stop.is_set():
        QMessageBox.warning(
            progress.parentWidget(), title, f"Path tracing failed:\n{state['error']}"
        )
        return None
    return state["result"]


def _duration(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 5400:
        return f"{round(seconds / 60)} min"
    return f"{seconds / 3600:.1f} h"
