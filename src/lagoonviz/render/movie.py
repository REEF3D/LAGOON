# SPDX-License-Identifier: GPL-3.0-or-later
"""Animations: render a session frame by frame, off screen, into an MP4 (or PNGs).

    lagoon-render run/ wave.mp4 --size 1920x1080 --fps 25
    lagoon-render figure.lagoon-session wave.mp4 --start 110 --end 400 --every 2

Frames are drawn off screen at the requested size, so the film is smooth whatever
the window does. The next frame is read while the current one is drawn. MP4 needs
the ``imageio-ffmpeg`` package (it brings its own ffmpeg); without it, or for a
path without ``.mp4``/``.mov``, numbered PNGs are written instead.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
import time as time_module
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lagoonviz.core import Session
from lagoonviz.core.data.manager import BETWEEN_PART, GAP

#: ``overlay(image, time) -> image`` draws on a finished RGBA frame (time label, colour bars)
Overlay = Callable[[np.ndarray, float], np.ndarray]
#: ``progress(done, total) -> keep going``
Progress = Callable[[int, int], bool]

MOVIE_SUFFIXES = (".mp4", ".mov", ".m4v")
#: a smooth film has no more pictures than this (over an hour of video)
MOST_PICTURES = 100_000
#: frames read ahead while one is drawn, and the threads reading them (balanced
#: memory use; lagoonviz.core.memory sets them for each mode)
READ_AHEAD = 6
READERS = 3

log = logging.getLogger("lagoon.movie")

#: from this width up, films are encoded by the Mac's video hardware when it can
#: (4K with libx264 took longer than drawing the frames)
HARDWARE_WIDTH = 2560
#: bits per pixel and frame for the hardware encoder (about 31 Mbit/s for 4K at 25 fps)
HARDWARE_BITS = 0.15
#: how the last film was made: frames, size, seconds, encoder, time spent per stage
LAST_FILM: dict = {}
_HARDWARE: dict[str, bool] = {}


def frame_times(
    session: Session, start: int | None = None, end: int | None = None, every: int = 1
) -> list[float]:
    """Times of the frames to film: the timeline's frames ``start`` to ``end`` (both
    included, numbered as the timeline shows them; default: the session's play
    range, else all), every ``every``-th one. With a run log the times are the
    logged ones."""
    times, steps, _ = session.data.timeline()
    if not len(steps):
        return []
    played = session.scene.play_range
    if played is not None:
        nearest = [int(steps[int(np.abs(np.asarray(times) - t).argmin())]) for t in played]
        start = nearest[0] if start is None else start
        end = nearest[1] if end is None else end
    start = int(steps[0]) if start is None else int(start)
    end = int(steps[-1]) if end is None else int(end)
    chosen = np.nonzero((steps >= start) & (steps <= end))[0][:: max(int(every), 1)]
    return [float(times[i]) for i in chosen]


def smooth_times(
    session: Session,
    start: int | None = None,
    end: int | None = None,
    fps: float = 25.0,
    speed: float | None = None,
) -> list[float]:
    """Times for a film that runs smoothly at ``speed`` times the real speed (0.5: slow
    motion; None: what suits the outputs, 1 for waves, more where they are minutes apart:
    :func:`film_speed`), whatever the outputs' interval: ``speed / fps`` seconds from
    picture to picture, from frame ``start`` to ``end`` as :func:`frame_times`. Where
    outputs are missing the film goes on with the next one. For :func:`write_movie` with
    ``smooth=True``."""
    times = np.asarray(frame_times(session, start, end), float)
    if len(times) < 2:
        return [float(t) for t in times]
    if not session.data.time_in_seconds():
        raise ValueError("a smooth film needs the output times in seconds")
    speed = film_speed(session) if speed is None else float(speed)
    step = speed / float(fps)
    if not step > 0:
        raise ValueError("the speed and the frames per second must be above 0")
    parts = _smooth_parts(times, step)
    count = sum(n for _, n in parts)
    if count > MOST_PICTURES:
        raise ValueError(
            f"{count} pictures at {speed:g} times the real speed: a higher speed is needed "
            f"for a film ({film_speed(session):g} suits these outputs)"
        )
    return [first + i * step for first, n in parts for i in range(n)]


def _smooth_parts(times: np.ndarray, step: float) -> list[tuple[float, int]]:
    """(first time, pictures) of each part of a smooth film without outputs missing."""
    gaps = np.diff(times)
    usual = gaps[gaps > 0]
    if not len(usual):
        return [(float(times[0]), 1)]
    cuts = np.flatnonzero(gaps > GAP * np.median(usual)) + 1
    return [
        (float(part[0]), int(np.floor((part[-1] - part[0]) / step + 1e-6)) + 1)
        for part in np.split(times, cuts)
    ]


def smooth_count(
    session: Session, start: int | None, end: int | None, fps: float, speed: float
) -> int:
    """How many pictures :func:`smooth_times` would give (at any speed, at once)."""
    times = np.asarray(frame_times(session, start, end), float)
    if len(times) < 2:
        return len(times)
    return sum(n for _, n in _smooth_parts(times, float(speed) / float(fps)))


def film_speed(session: Session) -> float:
    """The speed that suits a smooth film of the run, whatever part of it is filmed
    (:func:`lagoonviz.core.playback.fitting_speed`)."""
    from lagoonviz.core.playback import fitting_speed

    times = np.asarray(session.data.timeline()[0], float)
    duration = float(times[-1] - times[0]) if len(times) > 1 else None
    return fitting_speed(session.data.output_interval(), duration)


class OffscreenView:
    """A session drawn off screen; :meth:`render` gives the image at a time."""

    def __init__(
        self,
        session: Session,
        size: tuple[int, int] = (1600, 900),
        style: str = "studio",
        view: str | None = None,
        scale: float = 1.0,
    ) -> None:
        """``size``: the image's pixels; ``scale``: how many of them to a pixel of
        the view drawn (2: as the 3D view on a screen half as wide, twice as sharp:
        lines, markers and text as thick relative to the image)."""
        import pygfx as gfx

        from lagoonviz.render.scene3d import SceneRenderer

        self.session = session
        if view and view.startswith("2d"):  # "2d" (the session's 2D side), "2d-front", ...
            side = view.partition("-")[2] or None
            session.set_plan_view(True, side)  # as the 2D view shows it
        self.size = (int(size[0]), int(size[1]))
        self.scale = max(float(scale), 0.1)
        self.canvas = _offscreen_canvas(self.size, self.scale)
        self.renderer = gfx.WgpuRenderer(self.canvas)
        _within_limits(self.renderer, self.size)
        self.scene = SceneRenderer(style)
        self.view = view
        self._camera_set = False
        #: what each "Case set-up" item was last drawn from (DataManager.setup_signature)
        self._setup_drawn: dict[str, tuple | None] = {}
        #: the background maps' credits in the corner of the image (figures put
        #: them in their axes instead)
        self.credit = True
        self.camera: dict | None = None  # a film's shot: its camera, whatever the session's
        self._ships = None  # the ships under way, whose waves are drawn
        self._loads = None  # the bodies whose force is in the results, found when wanted
        #: the Sea look's white water (lagoonviz.render.foam_layer), made when wanted
        self._foam = None

    def show(self, time: float | None = None) -> None:
        """Bring the scene to a time: load the frames, update meshes and gauges."""
        session = self.session
        if time is not None:
            session.set_time(time)
        self.scene.set_sea_look(session.scene.sea_look)
        self.scene.quays = session.scene.quays
        if self.scene.sea:
            self.scene.set_water_time(session.scene.time, session.data.picture_interval())
            self.scene.set_sea_waves(session.data.sea_waves(), session.data.makes_waves())
        for item_id in session.data.data_items():
            item = session.scene.get(item_id)
            if not session.data.shown(item_id):  # switched off, or results in the set-up
                self.scene.remove(item_id)  # (and its frames not read)
                self.scene.update_box(item_id, session.data.outline_alone(item_id))
                continue
            mesh = session.data.load_drawn(item_id)
            if mesh is None:
                self.scene.remove(item_id)  # no output of this run at this time
            else:
                shown = session.data.display(item_id, mesh)
                self.scene.update(item.kind, shown)
                self.scene.update_contours(
                    item_id, session.data.contour_lines(item_id, mesh, shown)
                )
                self.scene.update_iso_line(item_id, session.data.iso_line(item_id, mesh, shown))
                self.scene.update_vectors(item_id, session.data.vector_arrows(item_id, mesh, shown))
                self.scene.update_lic(item_id, session.data.lic_texture(item_id, mesh, shown))
                self.scene.update_trails(item_id, session.data.particle_trails(item_id, mesh))
                self.scene.update_outlines(
                    item_id, session.data.patch_outlines(item_id, mesh, shown)
                )
                self.scene.update_grid_lines(
                    item_id, session.data.amr_grid_lines(item_id, mesh, shown)
                )
                self.scene.update_side_line(item_id, session.data.side_line(item_id, mesh, shown))
                self.scene.update_box(item_id, session.data.volume_outline(item_id, mesh, shown))
        profiles = set(session.data.profile_items())
        for item_id in session.data.series_items() + sorted(profiles):
            data = session.data
            marks = (
                data.profile_marks(item_id) if item_id in profiles else data.gauge_marks(item_id)
            )
            if marks is None or not data.drawn(item_id):
                self.scene.remove_gauges(item_id)
            else:
                self.scene.update_gauges(marks)
        for item_id in session.data.setup_items():  # the "Case set-up" items
            signature = session.data.setup_signature(item_id)
            if signature is not None and self._setup_drawn.get(item_id) == signature:
                continue  # unchanged since the last frame
            marks = session.data.setup_marks(item_id)
            if marks is None:
                self.scene.remove_setup(item_id)
            else:
                self.scene.update_setup(marks)
            self._setup_drawn[item_id] = signature
        backgrounds = session.data.backgrounds
        for item_id in self.scene.background_ids:
            if item_id not in backgrounds.items():
                self.scene.remove_background(item_id)
        for item_id in backgrounds.items():  # background maps (made now if needed)
            made = backgrounds.image(item_id) if session.data.drawn(item_id) else None
            if made is None:
                self.scene.remove_background(item_id)
            else:
                self.scene.update_background(backgrounds.shown(item_id, made))
        if not self._camera_set:
            cases = [i.id for i in session.scene if i.kind == "case"]
            norths = [session.data.backgrounds.north(c) for c in cases]
            self.scene.set_north(next((n for n in norths if n is not None), None))
            plan = session.scene
            if plan.flat:
                self.scene.set_plan(True)
            two_d = (self.view or "").startswith("2d")
            if two_d or (plan.plan_view and not self.view and not plan.camera):
                self.scene.set_two_d(True)  # a 2D view: no shadows, as in the window
            if two_d or (plan.plan_view and not self.view and not plan.camera):
                # orthographic from the 2D view's side, as the 2D view
                self.scene.set_orthographic(True)
                self.scene.frame(plan.plan_side)
            elif self.view:
                self.scene.frame(self.view)
            elif session.scene.camera:
                self.scene.set_camera_state(session.scene.camera)
            else:
                self.scene.frame("perspective")
            self._camera_set = True
        self._show_foam()
        if self.scene.wants_forces():
            from lagoonviz.core.force_arrows import arrows, loads

            if self._loads is None:
                self._loads = loads(session)
            self.scene.set_forces(arrows(self._loads, session.scene.time))
        level = self.scene.wants_ship_waves()
        if level is not None:
            from lagoonviz.core.ship_waves import Ships

            if self._ships is None or self._ships.signature() != Ships(session).signature():
                self._ships = Ships(session)
            self.scene.set_ship_waves(self._ships.at(session.scene.time, level))
        self.scene.films = True
        self.scene.clock_moves = session.scene.clock is not None and session.scene.clock.moves
        if session.sun_direction() is not None or self.scene.sun_override is not None:
            self.scene.set_sun_direction(session.sun_direction())  # the session's sun
        self.scene.place = session.data.place
        self.scene.set_sky(session.scene.sky)
        # the camera path through the keyframes, when it is on: the camera of this time
        state = session.camera_at() if self.camera is None else self.camera
        if state is not None:
            self.scene.set_camera_state(state)
        self.scene.set_rotors(
            session.data.rotors(), session.scene.time, session.data.picture_interval()
        )

    def _show_foam(self) -> None:
        """The Sea look's white water at the session's time."""
        if self.scene.wants_foam() is None:
            self.scene.set_foam(None)
            return
        from lagoonviz.render.foam_layer import FoamLayer

        fresh = FoamLayer(self.session)
        if self._foam is None or self._foam.signature() != fresh.signature():
            self._foam = fresh
        self.scene.set_foam(self._foam.picture(self.session.scene.time))

    def render(self, time: float | None = None) -> np.ndarray:
        """The (h, w, 4) uint8 RGBA image at a time (default: the session's time)."""
        self.show(time)
        self.canvas.request_draw(lambda: self.scene.render(self.renderer))
        image = np.asarray(self.canvas.draw())
        image = image[..., :4].astype(np.uint8) if image.dtype != np.uint8 else image
        if self.credit:
            names = [*self.session.data.backgrounds.attributions(), *self.scene.map_credits()]
            image = credit(image, list(dict.fromkeys(names)))
        return image


def _dimmed(image: np.ndarray, light: float) -> np.ndarray:
    """A frame on its way from or to black."""
    table = np.round(np.arange(256) * (light * light * (3 - 2 * light))).astype(np.uint8)
    out = np.array(image)
    out[..., :3] = table[out[..., :3]]
    return out


def credit(image: np.ndarray, credits: list[str]) -> np.ndarray:
    """The credits of the background maps in the lower right corner of a frame
    (their sources' terms ask for them)."""
    if not credits:
        return image
    from PIL import Image, ImageDraw, ImageFont

    picture = Image.fromarray(np.ascontiguousarray(image[..., :4]), "RGBA")
    size = max(10, picture.height // 60)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(picture, "RGBA")
    text = " · ".join(credits)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    pad = size // 3
    x = picture.width - (right - left) - 2 * pad
    y = picture.height - (bottom - top) - 2 * pad
    draw.rectangle((x, y, picture.width, picture.height), fill=(255, 255, 255, 150))
    draw.text((x + pad - left, y + pad - top), text, fill=(28, 35, 48, 255), font=font)
    return np.asarray(picture, np.uint8)


def write_movie(
    session: Session,
    path: str | Path,
    times: list[float] | None = None,
    size: tuple[int, int] = (1920, 1080),
    fps: float = 25.0,
    style: str = "studio",
    view: str | None = None,
    overlay: Overlay | None = None,
    progress: Progress | None = None,
    legend: bool = False,
    smooth: bool = False,
    shots: bool = False,
) -> Path:
    """Film the session. Returns what was written: the movie file, or the folder of
    PNGs. Stops early (keeping what was written) when ``progress`` returns False.
    ``legend``: the time and the colour bars on the frames, where the session's
    legend layout puts them (:meth:`Session.set_legend`); the session's captions
    (:meth:`Session.set_captions`) are always on them. ``shots``: the session's shots
    (:meth:`Session.add_shot`), one after the other, in place of ``times``, each with its
    own captions and colours where it has some.
    ``smooth``: at times between outputs (:func:`smooth_times`) the water and what moves
    are drawn between them (:mod:`lagoonviz.core.data.between`), not as at the output
    before."""
    path = Path(path).expanduser()
    if legend and overlay is None:
        from lagoonviz.render.legend_overlay import LegendOverlay

        overlay = LegendOverlay(session, style)
    times = frame_times(session) if times is None else list(times)
    pictures = None
    if shots:
        from lagoonviz.core.shots import plan

        pictures = plan(session.scene.shots, fps, session.follower)
        times, smooth = [p.time for p in pictures], session.data.time_in_seconds()
    if not times:
        raise ValueError("nothing to film: no frames in the session")
    size = (int(size[0]) // 2 * 2, int(size[1]) // 2 * 2)  # H.264 needs even sizes
    view_ = OffscreenView(session, size, style, view)
    sink, encoder = (
        _movie_sink(path, size, fps) if path.suffix.lower() in MOVIE_SUFFIXES else (None, "PNG")
    )
    folder = None
    if sink is None:
        folder = path.with_suffix("") if path.suffix else path
        folder.mkdir(parents=True, exist_ok=True)
    data = session.data
    data.moving = False  # films at full detail, whatever the timeline did
    before = data.smooth, data.between
    data.between = False
    if smooth and len(times) > 1:
        steps = np.diff(times)
        data.start_between(float(np.median(steps[steps > 0])) if (steps > 0).any() else 0.0)
    # reading several frames ahead, and encoding beside the drawing: the three used to
    # take turns, and reading one frame at a time was most of an export
    from lagoonviz.core import memory

    use = memory.current()
    read_ahead = use.film_read_ahead
    readers = ThreadPoolExecutor(use.film_readers, thread_name_prefix="lagoon-movie-read")
    writer = ThreadPoolExecutor(1, thread_name_prefix="lagoon-movie-write")
    spent = {"waiting for data": 0.0, "drawing": 0.0, "overlay": 0.0, "encoding": 0.0}
    started = time_module.perf_counter()

    def preload(when: float) -> None:
        for item_id in data.shown_items():
            data.load_drawn(item_id, when)

    def write(number: int, image: np.ndarray) -> None:
        if sink is not None:
            # RGBA as drawn, without a copy (ffmpeg drops the alpha)
            sink.send(memoryview(np.ascontiguousarray(image).reshape(-1)))
        else:
            from lagoonviz.render.offscreen import write_png

            write_png(folder / f"frame_{number:05d}.png", image)

    if len(times):
        # the first frame first: its size says how many fit in the frame budget (a
        # frame read too far ahead is pushed out before it is drawn, and read again)
        preload(times[0])
        step = sum(
            data.cache.size_hint(key) or 0
            for key in (data.drawn_key(i, times[0]) for i in data.shown_items())
            if key is not None
        )
        if step:
            room = data.cache.max_bytes * (BETWEEN_PART if smooth else 1.0)
            read_ahead = max(1, min(read_ahead, int(room // step) - 2))
    ahead = {i: readers.submit(preload, times[i]) for i in range(min(read_ahead, len(times)))}
    written = None
    done = 0
    from lagoonviz.render.captions import caption_overlay

    captions = caption_overlay(session)
    try:
        for number, time in enumerate(times):
            clock = time_module.perf_counter()
            ahead.pop(number).result()  # this frame's data is read
            following = number + read_ahead
            if following < len(times):
                ahead[following] = readers.submit(preload, times[following])
            spent["waiting for data"] += time_module.perf_counter() - clock
            clock = time_module.perf_counter()
            if pictures is not None:
                one = pictures[number]
                view_.camera = one.camera
                if session.shown_shot.put(session.scene.shots[one.shot], words=True) or not number:
                    captions = caption_overlay(session)  # (its own words and colours)
            image = view_.render(time)
            spent["drawing"] += time_module.perf_counter() - clock
            if overlay is not None:
                clock = time_module.perf_counter()
                image = overlay(image, time)
                spent["overlay"] += time_module.perf_counter() - clock
            else:
                image = np.array(image, copy=True)  # the next drawing may reuse the buffer
            if pictures is not None and pictures[number].light < 1:
                image = _dimmed(image, pictures[number].light)
            if captions is not None:
                clock = time_module.perf_counter()
                image = captions(image, time)
                spent["overlay"] += time_module.perf_counter() - clock
            clock = time_module.perf_counter()
            if written is not None:
                written.result()  # one frame at a time in the encoder's queue
            spent["encoding"] += time_module.perf_counter() - clock
            written = writer.submit(write, number, image)
            done = number + 1
            if progress is not None and not progress(done, len(times)):
                break
        if written is not None:
            clock = time_module.perf_counter()
            written.result()
            spent["encoding"] += time_module.perf_counter() - clock
    finally:
        for future in ahead.values():
            future.cancel()
        readers.shutdown(wait=True, cancel_futures=True)
        data.smooth, data.between = before
        if pictures is not None:
            session.shown_shot.take_off()
        writer.shutdown(wait=True)
        if sink is not None:
            clock = time_module.perf_counter()
            sink.close()  # ffmpeg finishes encoding
            spent["encoding"] += time_module.perf_counter() - clock
    total = time_module.perf_counter() - started
    LAST_FILM.clear()
    LAST_FILM.update(frames=done, size=size, seconds=total, encoder=encoder, spent=dict(spent))
    log.info(
        "film: %d frames %dx%d in %.1f s (%.1f frames/s, %s); %s",
        done,
        size[0],
        size[1],
        total,
        done / max(total, 1e-9),
        encoder,
        ", ".join(f"{name} {seconds:.1f} s" for name, seconds in spent.items()),
    )
    return path if sink is not None else folder


def film_summary() -> str:
    """How the last film went, for the status bar: frames per second and where the
    time went."""
    if not LAST_FILM:
        return ""
    total = max(LAST_FILM["seconds"], 1e-9)
    width, height = LAST_FILM["size"]
    stages = ", ".join(
        f"{name} {100 * seconds / total:.0f} %"
        for name, seconds in LAST_FILM["spent"].items()
        if seconds / total >= 0.05
    )
    return (
        f"{LAST_FILM['frames']} frames {width}×{height} in {total:.0f} s "
        f"({LAST_FILM['frames'] / total:.1f} frames/s, {LAST_FILM['encoder']}; {stages})"
    )


def hardware_encoder() -> bool:
    """True if ffmpeg can encode H.264 with the Mac's video hardware (VideoToolbox):
    tried once with a tiny film."""
    if "h264_videotoolbox" in _HARDWARE:
        return _HARDWARE["h264_videotoolbox"]
    works = False
    if sys.platform == "darwin":
        try:
            import imageio_ffmpeg

            with tempfile.TemporaryDirectory() as folder:
                result = subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=blue:s=256x144:d=0.2",
                        "-c:v",
                        "h264_videotoolbox",
                        "-b:v",
                        "1M",
                        str(Path(folder) / "probe.mp4"),
                    ],
                    capture_output=True,
                    timeout=20,
                )
                works = result.returncode == 0 and (Path(folder) / "probe.mp4").stat().st_size > 0
        except Exception:  # noqa: BLE001 (no ffmpeg, no encoder: the software one is used)
            works = False
    _HARDWARE["h264_videotoolbox"] = works
    return works


def encoder_settings(size: tuple[int, int], fps: float, hardware: bool) -> tuple[str, list[str]]:
    """The codec and its settings: the Mac's video hardware for large films when it
    is there (several times faster than libx264 at 4K), else libx264."""
    common = ["-movflags", "+faststart"]
    if hardware and size[0] >= HARDWARE_WIDTH:
        rate = int(HARDWARE_BITS * size[0] * size[1] * fps)
        return "h264_videotoolbox", [
            "-b:v",
            str(rate),
            "-maxrate",
            str(int(1.5 * rate)),
            "-bufsize",
            str(2 * rate),
            "-profile:v",
            "high",
            *common,
        ]
    # visually lossless, plays everywhere (QuickTime, PowerPoint, browsers); "fast"
    # encodes about twice as fast as "medium", "veryfast" (large films) again faster
    preset = "veryfast" if size[0] >= HARDWARE_WIDTH else "fast"
    return "libx264", ["-crf", "17", "-preset", preset, *common]


def _movie_sink(path: Path, size: tuple[int, int], fps: float):
    """An ffmpeg pipe taking RGBA frames and the encoder's name, or (None, "PNG")
    when imageio-ffmpeg is missing."""
    try:
        import imageio_ffmpeg
    except ImportError:
        return None, "PNG"
    path.parent.mkdir(parents=True, exist_ok=True)
    hardware = size[0] >= HARDWARE_WIDTH and hardware_encoder()
    codec, settings = encoder_settings(size, fps, hardware)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size,
        fps=fps,
        codec=codec,
        pix_fmt_in="rgba",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=2,
        ffmpeg_log_level="error",
        output_params=settings,
    )
    writer.send(None)  # start ffmpeg
    return writer, {"h264_videotoolbox": "VideoToolbox"}.get(codec, codec)


def movie_available() -> bool:
    """True if MP4 can be written (imageio-ffmpeg installed)."""
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        return False
    return True


def _offscreen_canvas(size: tuple[int, int], scale: float = 1.0):
    """A canvas of ``size`` pixels, drawn as a view ``scale`` times smaller."""
    try:
        from rendercanvas.offscreen import RenderCanvas
    except ImportError:  # pygfx before rendercanvas
        from wgpu.gui.offscreen import WgpuCanvas as RenderCanvas
    logical = (size[0] / scale, size[1] / scale)
    try:
        return RenderCanvas(size=logical, pixel_ratio=scale)
    except TypeError:
        return RenderCanvas(size=size)


#: the largest image side when the GPU does not say [px] (WebGPU's default limit)
TEXTURE_LIMIT = 8192


def texture_limit() -> int:
    """The largest image side the GPU draws in one go [px]."""
    try:
        from pygfx.renderers.wgpu import get_shared

        return int(get_shared().device.limits["max-texture-dimension-2d"])
    except Exception:  # noqa: BLE001 (no GPU asked yet, an older wgpu: the default)
        return TEXTURE_LIMIT


def _within_limits(renderer, size: tuple[int, int]) -> None:
    """Images drawn at twice their pixels and shrunk (smooth edges) when that fits on
    the GPU, else at their pixels; too large even so: an error that says how large
    can be. (pygfx would draw a view scaled 2 or more at its pixels only.)"""
    limit = texture_limit()
    side = max(size)
    if side > limit:
        raise ValueError(
            f"{size[0]} × {size[1]} pixels is more than the GPU draws ({limit} pixels a "
            "side at most): choose a smaller size"
        )
    try:
        renderer.pixel_scale = 2.0 if 2 * side <= limit else 1.0
    except (AttributeError, TypeError, ValueError):
        pass  # an older pygfx: as it draws
