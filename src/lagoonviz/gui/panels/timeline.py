# SPDX-License-Identifier: GPL-3.0-or-later
"""Timeline: play, step and scrub through the frames of the loaded cases.

With a case loaded the slider moves frame by frame; the time is shown in seconds
when the output interval is known (``ctrl.txt`` or the case's property), else as
the frame number. Playback waits for each frame to be loaded before moving on and
asks the loader to read the next frames ahead.

Camera keyframes: the key button stores the 3D view at this time, the slider marks
the keys, and the path button makes the views and films follow the smooth camera
path through them (``lagoonviz.core.camera_path``).

The play range: two thick stripes on the slider, at its ends unless moved, mark
where playing starts and ends (dragged with the mouse; saved with the session, and
the export dialog starts from it). The repeat button plays the range again and
again; off, playing stops at its end.

Smooth playing: at the real speed (or times it), with pictures between the outputs
(:mod:`lagoonviz.core.data.between`): the water, boats and what else moves. Only drawn:
once it pauses, the time goes to the nearest output, and every value is one of REEF3D's.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIntValidator, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QToolButton,
    QWidget,
)

from lagoonviz.core.data.manager import GAP, BackgroundLoader
from lagoonviz.core.playback import Pacer, fitting_speed, span
from lagoonviz.core.smooth import advice, speeds, why_not
from lagoonviz.gui.bridge import SessionBridge
from lagoonviz.gui.icons import icon
from lagoonviz.gui.perf import PERF
from lagoonviz.gui.smooth import SpeedBox
from lagoonviz.gui.theme import COLORS

log = logging.getLogger("lagoon.timeline")

#: slider resolution without data (time in seconds up to "End")
STEPS = 1000
#: smooth playing: pictures per second when the computer keeps up (else it leaves some
#: out)
SMOOTH_FPS = 25
#: playing that waits longer than this [s] for a picture says for what, and asks again for
#: one that got lost
STALLED = 2.0
#: errors one after the other at which playing stops
MOST_ERRORS = 5
DEFAULT_FPS = 12
#: the fastest playback offered (ProMotion screens draw 120 frames per second)
MAX_FPS = 240


#: how near (pixels) a press must be to a range stripe to drag it
STRIPE_REACH = 7


class ClickSlider(QSlider):
    """A slider that goes where it is pressed and follows the mouse until let go.

    Qt's own slider, pressed beside its handle, steps a page towards the mouse and
    keeps stepping while the button is held. While playing, the handle moves away
    with every frame, so it stepped back again and again: the handle jumped back and
    forth and never got anywhere. Here the left button always drags: the handle goes
    under the mouse at once, the slider counts as held (``isSliderDown``) until the
    button is let go, and nothing steps on its own.
    """

    #: a range stripe is being dragged: the range (start, end) in slider values
    rangeMoved = Signal(int, int)
    #: a range stripe was let go
    rangeReleased = Signal()

    def __init__(self, *args, ranged: bool = True) -> None:
        super().__init__(*args)
        #: a play range with its stripes (the timeline); False: a plain slider
        self.ranged = ranged
        self._dragging = False
        #: slider values marked with a small diamond (the camera keyframes)
        self.markers: list[int] = []
        #: the play range in slider values (None: the whole slider)
        self.play_range: tuple[int, int] | None = None
        self._stripe: int | None = None  # 0 or 1 while a stripe is dragged
        if ranged:  # twice a slider's usual height: room for tall stripes, easy to grab
            self.setMinimumHeight(2 * self.sizeHint().height())

    def bounds(self) -> tuple[int, int]:
        """The play range in slider values, within the slider."""
        low, high = self.play_range or (self.minimum(), self.maximum())
        low = min(max(low, self.minimum()), self.maximum())
        high = min(max(high, low), self.maximum())
        return low, high

    def set_play_range(self, play_range: tuple[int, int] | None) -> None:
        self.play_range = None if play_range is None else (int(play_range[0]), int(play_range[1]))
        self.update()

    def initStyleOption(self, option) -> None:  # noqa: N802 (Qt naming)
        """The groove a little in from both ends: room for the range stripes beside the
        handle (Qt 6 asks this for painting and for the handle's place alike)."""
        super().initStyleOption(option)
        inset = self._inset()
        option.rect = option.rect.adjusted(inset, 0, -inset, 0)

    def _inset(self) -> int:
        """How far the groove sits in from each end: a stripe's width beyond the handle."""
        return int(self._gap()) + 4 if self.ranged else 0

    def _gap(self) -> float:
        """How far a range stripe stands beyond the handle's centre: just clear of the
        handle, so at the ends both can be grabbed."""
        handle = self.style().pixelMetric(QStyle.PM_SliderLength, None, self)
        return handle / 2 + STRIPE_REACH  # a press on the handle never takes the stripe

    def stripe_x(self, which: int) -> float:
        """Where a range stripe is drawn: the start's left of its handle position, the
        end's right of it."""
        low, high = self.bounds()
        if which == 0:
            return self.x_of(low) - self._gap()
        return self.x_of(high) + self._gap()

    def _stripe_at(self, x: float) -> int | None:
        """The range stripe under a horizontal position (the nearer one), or None."""
        if not self.ranged:
            return None
        distances = [abs(x - self.stripe_x(0)), abs(x - self.stripe_x(1))]
        nearest = (
            0
            if distances[0] < distances[1]
            or (distances[0] == distances[1] and x < self.stripe_x(0))
            else 1
        )
        return nearest if distances[nearest] <= STRIPE_REACH else None

    def set_markers(self, values: list[int]) -> None:
        self.markers = sorted(set(int(v) for v in values))
        self.update()

    def _groove(self) -> tuple[float, float, QStyleOptionSlider]:
        """Where the handle's centre is at the minimum, and how far it can travel."""
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        groove = self.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderGroove, self)
        handle = self.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderHandle, self)
        return groove.x() + handle.width() / 2, max(groove.width() - handle.width(), 1), option

    def x_of(self, value: int) -> float:
        """The horizontal position of a slider value in the widget."""
        start, span, option = self._groove()
        return start + QStyle.sliderPositionFromValue(
            self.minimum(), self.maximum(), int(value), round(span), option.upsideDown
        )

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        self._paint_range(painter)
        if not self.markers:
            painter.end()
            return
        colour = QColor(COLORS["cursor"])
        r = 4.5
        y = min(self.height() - r - 1, self.height() / 2 + 11)  # under the groove and handle
        for value in self.markers:
            if not self.minimum() <= value <= self.maximum():
                continue
            x = self.x_of(value)
            path = QPainterPath(QPointF(x, y - r))
            path.lineTo(x + r, y)
            path.lineTo(x, y + r)
            path.lineTo(x - r, y)
            path.closeSubpath()
            painter.fillPath(path, colour)
        painter.end()

    def _paint_range(self, painter: QPainter) -> None:
        """The play range: outside it the slider is dimmed, at its ends thick stripes."""
        if not self.ranged:
            return
        low, high = self.bounds()
        x0, x1 = self.stripe_x(0), self.stripe_x(1)
        shade = QColor(COLORS["text"])
        shade.setAlphaF(0.12)
        if low > self.minimum():
            painter.fillRect(QRectF(0, 2, x0, self.height() - 4), shade)
        if high < self.maximum():
            painter.fillRect(QRectF(x1, 2, self.width() - x1, self.height() - 4), shade)
        stripe = QColor(COLORS["accent"])
        for x in (x0, x1):
            painter.fillRect(QRectF(x - 2.5, 2, 5, self.height() - 4), stripe)

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        event.ignore()  # scrolling (two fingers on a trackpad) must not move the time

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self._stripe = self._stripe_at(event.position().x())
        if self._stripe is not None:  # a range stripe: drag it, the time stays
            event.accept()
            return
        self._dragging = True
        self.setSliderDown(True)  # first, so playing leaves the handle alone
        self.setSliderPosition(self.value_at(event.position().x()))
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._stripe is not None:
            x = event.position().x()
            low, high = self.bounds()
            if self._stripe == 0:  # the stripe under the mouse, beside its handle position
                low = min(self.value_at(x + self._gap()), high)
            else:
                high = max(self.value_at(x - self._gap()), low)
            if (low, high) != self.bounds():
                self.play_range = (low, high)
                self.update()
                self.rangeMoved.emit(low, high)
            event.accept()
            return
        if not self._dragging:
            super().mouseMoveEvent(event)
            return
        self.setSliderPosition(self.value_at(event.position().x()))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._stripe is not None and event.button() == Qt.LeftButton:
            self._stripe = None
            self.rangeReleased.emit()
            event.accept()
            return
        if not self._dragging or event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        self._dragging = False  # the handle stays where the press or the last move put it
        self.setSliderDown(False)
        event.accept()

    def value_at(self, x: float) -> int:
        """The slider value under a horizontal position in the widget."""
        start, span, option = self._groove()
        return QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), round(x - start), round(span), option.upsideDown
        )


SMOOTH_TIP = (
    "Smooth playing: at the real speed, or another one from the arrow's menu, with the "
    "motion between the outputs drawn too (only drawn: a pause shows the nearest output)"
)


class TimelinePanel(QWidget):
    #: a line for the status bar
    statusMessage = Signal(str)
    #: the key button: store the 3D view as a camera keyframe at this time
    keyRequested = Signal()

    def __init__(
        self,
        bridge: SessionBridge,
        parent: QWidget | None = None,
        loader: BackgroundLoader | None = None,
        busy: Callable[[], bool] | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("timeline")
        self.session = bridge.session
        self.loader = loader
        self.busy = busy or (lambda: False)
        self.n_frames = 0
        self.times = np.zeros(0)
        self.steps = np.zeros(0, int)
        self.first_frame = 0  # outputs before it hold no data of the shown runs
        self.dt = 1.0
        self.unit = "frame"

        def tool(name: str, tip: str, slot) -> QToolButton:
            button = QToolButton()
            button.setIcon(icon(name))
            button.setIconSize(QSize(22, 22))
            button.setMinimumSize(38, 36)
            button.setToolTip(tip)
            button.setAutoRaise(True)
            if slot is not None:
                button.clicked.connect(slot)
            return button

        self.first_button = tool("first", "Start of the play range", self.go_to_start)
        self.prev_button = tool("previous", "Previous frame", lambda: self.step(-1))
        self.play_button = QToolButton()
        self.play_button.setText("Play")
        self.play_button.setIcon(icon("play", COLORS["cursor"]))
        self.play_button.setIconSize(QSize(28, 28))
        self.play_button.setMinimumSize(48, 40)
        self.play_button.setToolTip("Play / pause (Space in the viewport)")
        self.play_button.setCheckable(True)
        self.play_button.setAutoRaise(True)
        self.play_button.toggled.connect(self._toggle_play)
        self.next_button = tool("next", "Next frame", lambda: self.step(1))
        self.last_button = tool("last", "End of the play range", self.go_to_end)
        self.repeat_button = tool(
            "repeat", "Repeat: play the range again and again (off: stop at its end)", None
        )
        self.repeat_button.setCheckable(True)
        self.repeat_button.setChecked(True)

        self.smooth_button = tool("smooth", SMOOTH_TIP, None)
        self.smooth_button.setCheckable(True)
        self.smooth_button.toggled.connect(self._toggle_smooth)
        self.smooth_button.setText("Smooth")
        self.smooth_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.smooth_button.setPopupMode(QToolButton.MenuButtonPopup)
        self.speeds = QMenu(self.smooth_button)
        self.speeds.aboutToShow.connect(self._offer_speeds)
        self.smooth_button.setMenu(self.speeds)
        self.speed = SpeedBox(" × real speed")
        self.speed.valueChanged.connect(lambda _: self._set_smooth())
        self._fit = 1.0  # the speed that suits the outputs, set when these change
        self.speed.hide()

        self.key_button = tool(
            "keyframe", "Camera keyframe: the 3D view at this time (Ctrl+K)", self.keyRequested.emit
        )
        self.path_button = tool("camera_path", "Follow the camera path through the keyframes", None)
        self.path_button.setCheckable(True)
        self.path_button.toggled.connect(self._toggle_path)

        self.slider = ClickSlider(Qt.Horizontal)
        self.slider.setRange(0, STEPS)
        self.slider.valueChanged.connect(self._on_slider)
        # let go: the time is where the handle is, whatever happened meanwhile
        self.slider.sliderReleased.connect(lambda: self._on_slider(self.slider.value()))
        self.slider.sliderPressed.connect(lambda: self._set_moving(True))
        # taking the slider: the frames read ahead for playing make way
        self.slider.sliderPressed.connect(lambda: self.loader and self.loader.cancel_ahead())
        self.slider.sliderReleased.connect(lambda: self._set_moving(self.play_button.isChecked()))
        # the play range: dragged on the slider, kept in the session when let go
        self.slider.rangeReleased.connect(self._store_range)

        # "t = 12.50 s  (frame [ 25 ] / 120)": the frame number can be typed (Return
        # goes there); the time and the total around it are labels
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        # a plain text field for digits (a spin box without arrows, in the window's
        # style, put its text outside the box on macOS: blank, and not typable)
        self.frame_box = QLineEdit()
        self.frame_box.setValidator(QIntValidator(0, 10**9, self.frame_box))
        self.frame_box.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.frame_box.setToolTip("Type a frame number and press Return to go there")
        self.frame_box.returnPressed.connect(self._on_frame_typed)
        # typed and gone there (or left): the box follows the time again
        self.frame_box.editingFinished.connect(self._frame_box_done)
        self.total_label = QLabel()

        self.fps = QSpinBox()
        self.fps.setRange(1, MAX_FPS)
        self.fps.setValue(DEFAULT_FPS)
        self.fps.setSuffix(" fps")
        self.fps.setToolTip("Playback speed in frames per second")

        self.end_label = QLabel("End")
        self.end = QDoubleSpinBox()
        self.end.setRange(0.1, 1e7)
        self.end.setValue(60.0)
        self.end.setSuffix(" s")
        self.end.setToolTip("End time when no case is loaded")
        self.end.valueChanged.connect(lambda _: self._on_end())

        layout = QHBoxLayout(self)
        for widget in (self.first_button, self.prev_button, self.play_button, self.next_button):
            layout.addWidget(widget)
        layout.addWidget(self.last_button)
        layout.addWidget(self.repeat_button)
        layout.addWidget(self.smooth_button)
        layout.addWidget(self.key_button)
        layout.addWidget(self.path_button)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.label)
        layout.addWidget(self.frame_box)
        layout.addWidget(self.total_label)
        layout.addWidget(self.fps)
        layout.addWidget(self.speed)
        layout.addWidget(self.end_label)
        layout.addWidget(self.end)
        # shown in the full screen viewer, where there is no toolbar or menu to leave by
        self.exit_full_screen = QToolButton()
        self.exit_full_screen.setText("Exit full screen")
        self.exit_full_screen.setToolTip("Back to the window (Esc)")
        self.exit_full_screen.hide()
        layout.addWidget(self.exit_full_screen)

        # playback: one single-shot timer, scheduled after each step. Waiting for a
        # frame re-checks every few milliseconds, so playing goes on as soon as the
        # data is there instead of a whole frame interval later.
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setTimerType(Qt.PreciseTimer)  # a few ms matter at 120 fps
        self.timer.timeout.connect(self._tick)
        self._last_step = 0.0
        self._last_picture = 0.0  # smooth playing: when the last one was asked for
        #: what playing waits for, in words (the window's views)
        self.waits_for: Callable[[], str] = lambda: ""
        self._waiting = 0.0  # since when playing waits for a picture
        self._errors = 0
        #: plays no faster than the frames ahead are read, while few are ready
        self.pacer = Pacer()
        self._asked: int | None = None  # frames read ahead at a time while playing
        bridge.timeChanged.connect(self._show_time)
        bridge.sceneChanged.connect(self._on_scene)
        self.update_range()

    def _on_scene(self, event: str, _item: str) -> None:
        if event == "play_range":
            self.show_play_range()
        elif event in ("camera_keys", "sun", "sky", "sea_look"):
            self.update_keys()
        elif event not in ("inputs", "highlight"):  # the input files: same outputs
            self.update_range()

    # ------------------------------------------------------------- range
    @property
    def has_frames(self) -> bool:
        return self.n_frames > 0

    @property
    def end_time(self) -> float:
        if self.has_frames:
            return float(self.times[-1])
        return self.end.value()

    def update_range(self) -> None:
        """Follow the frames of the loaded cases: REEF3D's output numbers (times from
        the output interval), or the times of the run log when REEF3D wrote one."""
        times, steps, unit = self.session.data.timeline()
        self.times = np.asarray(times, dtype=np.float64)
        self.steps = np.asarray(steps, dtype=int)
        n = int(self.steps[-1]) + 1 if self.steps.size else 0
        self.n_frames = n
        self.first_frame = int(self.steps[0]) if self.steps.size else 0
        self.unit = unit
        dt = self.session.data.print_interval()
        self.dt = dt or 1.0
        self.end.setVisible(not n)
        self.end_label.setVisible(not n)
        for button in (self.first_button, self.prev_button, self.next_button, self.last_button):
            button.setEnabled(self.steps.size > 1)
        can = self.steps.size > 1 and unit == "s"  # (its speed is in seconds)
        self.smooth_button.setEnabled(can)
        missing = f"\nNot here: {why_not(self.session)}" if n and not can else ""
        self.smooth_button.setToolTip(SMOOTH_TIP + missing)
        if not can:
            self.smooth_button.setChecked(False)
        self._fit_speed()
        self.slider.blockSignals(True)
        self.slider.setRange(self.first_frame, max(n - 1, 0) if n else STEPS)
        self.slider.setPageStep(max(1, self.steps.size // 20) if n else 50)
        self.slider.blockSignals(False)
        self.frame_box.setVisible(bool(n))
        self.total_label.setVisible(bool(n))
        self._fit_label()
        self._show_time(self.session.scene.time)
        self.update_keys()
        self.show_play_range()

    # ------------------------------------------------------------- play range
    def time_of(self, value: int) -> float:
        """The time of a slider value: its frame's, or its share of the end time."""
        if self.has_frames:
            frame = min(max(int(value), self.first_frame), self.n_frames - 1)
            return float(self.times[frame - self.first_frame])
        return value / STEPS * self.end_time

    def show_play_range(self) -> None:
        """The stripes where the session's play range is (at the ends without one)."""
        played = self.session.scene.play_range
        if played is None:
            self.slider.set_play_range(None)
            return
        self.slider.set_play_range((self.slider_value(played[0]), self.slider_value(played[1])))

    def play_bounds(self) -> tuple[int, int]:
        """The play range in slider values (frames)."""
        return self.slider.bounds()

    def _store_range(self) -> None:
        """A stripe let go: the range into the session (None when it is all of it)."""
        low, high = self.slider.bounds()
        if (low, high) == (self.slider.minimum(), self.slider.maximum()):
            self.session.set_play_range(None)
        else:
            self.session.set_play_range(self.time_of(low), self.time_of(high))

    def go_to_start(self) -> None:
        self._go_to_value(self.play_bounds()[0])

    def go_to_end(self) -> None:
        self._go_to_value(self.play_bounds()[1])

    def _go_to_value(self, value: int) -> None:
        if self.has_frames:
            self.go_to_frame(value)
        else:
            self.session.set_time(self.time_of(value))

    def update_keys(self) -> None:
        """Mark the camera keyframes on the slider; the path button follows the scene."""
        keys = self.session.scene.camera_keys
        self.slider.set_markers([self.slider_value(k["time"]) for k in keys])
        self.path_button.blockSignals(True)
        self.path_button.setChecked(bool(self.session.scene.camera_path and keys))
        self.path_button.blockSignals(False)
        self.path_button.setEnabled(bool(keys))

    def _toggle_path(self, on: bool) -> None:
        self.session.set_camera_path(on)

    def slider_value(self, time: float) -> int:
        """The slider value of a time: its frame, or its share of the end time."""
        if self.has_frames:
            return self.frame_of(time)
        return round(min(max(time / self.end_time, 0.0), 1.0) * STEPS)

    def key_here(self, time: float | None = None) -> float | None:
        """The time of the camera keyframe on the same slider step as ``time``
        (default: now), or None."""
        time = self.session.scene.time if time is None else time
        here = self.slider_value(time)
        for key in self.session.scene.camera_keys:
            if self.slider_value(key["time"]) == here:
                return float(key["time"])
        return None

    def _on_end(self) -> None:
        self._show_time(self.session.scene.time)
        self.update_keys()

    def _fit_label(self) -> None:
        """Fixed widths for the time label, the frame box and the total, as wide as
        their longest texts. When they took the width of each text, the slider beside
        them changed width with every frame and its handle jiggled back and forth
        while playing."""
        end = max(self.end_time, 1.0)
        last = "8" * len(str(max(self.n_frames - 1, 1)))
        digits = "8" * len(f"{end:.2f}".split(".")[0])
        if not self.has_frames:
            sample = f"t = {digits}.88 s"
        else:
            sample = f"t = {digits}.88 s  (frame" if self.unit == "s" else "frame"
        metrics = self.label.fontMetrics()
        self.label.setFixedWidth(metrics.horizontalAdvance(sample) + 8)
        self.total_label.setFixedWidth(metrics.horizontalAdvance(f"/ {last})") + 8)
        # the digits of the largest frame and one more, with the field's padding
        digits = self.frame_box.fontMetrics().horizontalAdvance(last + "8")
        self.frame_box.setFixedWidth(digits + 24)

    def position_text(self) -> str:
        """Where the timeline is, as one line: "t = 1.00 s  (frame 2 / 2)"."""
        if not self.has_frames:
            return self.label.text()
        frame = self.frame_box.text()
        if self.unit == "s":
            return f"{self.label.text()} {frame} {self.total_label.text()}"
        return f"frame {frame} {self.total_label.text()}"

    def _on_frame_typed(self) -> None:
        """A frame number typed and Return pressed: go there (past the ends: the
        first or last frame)."""
        text = self.frame_box.text().strip()
        if self.has_frames and text.isdigit():
            self.go_to_frame(int(text))
        self._show_time(self.session.scene.time)

    def _frame_box_done(self) -> None:
        """Return pressed or the field left: the box shows the frame again (also
        when what was typed was not a number) and follows the time."""
        self.frame_box.clearFocus()
        self._show_time(self.session.scene.time)

    # ------------------------------------------------------------- time
    def _index_of(self, time: float) -> int:
        """Index of the timeline frame nearest to a time."""
        right = int(np.searchsorted(self.times, time))
        if right <= 0:
            return 0
        if right >= self.times.size:
            return self.times.size - 1
        left = right - 1
        return left if time - self.times[left] <= self.times[right] - time else right

    def frame_of(self, time: float) -> int:
        if not self.has_frames:
            return 0
        return int(self.steps[self._index_of(time)])

    def go_to_frame(self, frame: int) -> None:
        if self.has_frames:
            frame = min(max(int(frame), self.first_frame), self.n_frames - 1)
            self.session.set_time(float(self.times[frame - self.first_frame]))

    def step(self, frames: int) -> None:
        self.go_to_frame(self.frame_of(self.session.scene.time) + frames)

    def _on_slider(self, value: int) -> None:
        if self.has_frames:
            self.go_to_frame(value)
        else:
            self.session.set_time(value / STEPS * self.end_time)

    def _show_time(self, time: float) -> None:
        held = self.slider.isSliderDown()  # the handle stays under the mouse
        self.slider.blockSignals(True)
        if self.has_frames:
            frame = self.frame_of(time)
            if not held:
                self.slider.setValue(frame)
            if not self.frame_box.hasFocus():  # not while a number is being typed
                self.frame_box.setText(str(frame))
            seconds = self.unit == "s"
            self.label.setText(f"t = {time:.2f} s  (frame" if seconds else "frame")
            self.total_label.setText(f"/ {self.n_frames - 1}" + (")" if seconds else ""))
        else:
            if not held:
                self.slider.setValue(round(min(time / self.end_time, 1.0) * STEPS))
            self.label.setText(f"t = {time:.2f} s")
        self.slider.blockSignals(False)

    def refresh_icons(self) -> None:
        """Draw the buttons again in the current theme's colours."""
        for button, name in (
            (self.first_button, "first"),
            (self.prev_button, "previous"),
            (self.next_button, "next"),
            (self.last_button, "last"),
            (self.key_button, "keyframe"),
            (self.path_button, "camera_path"),
            (self.repeat_button, "repeat"),
            (self.smooth_button, "smooth"),
        ):
            button.setIcon(icon(name))
        playing = self.play_button.isChecked()
        self.play_button.setIcon(icon("pause" if playing else "play", COLORS["cursor"]))

    # ------------------------------------------------------------- playback
    def _set_moving(self, moving: bool) -> None:
        """The time starts or stops moving: streaming shows large surfaces coarser
        meanwhile, every mode the iso-surfaces of large volumes, and at full detail
        again once it stands still."""
        data = self.session.data
        if data.moving == moving:
            return
        data.moving = moving
        if not moving:
            from lagoonviz.core import memory

            if memory.current().detail_points or data.coarse:
                data.coarse = False
                self.session.set_time(self.session.scene.time)  # full detail now

    def _toggle_play(self, playing: bool) -> None:
        self._set_moving(playing or self.slider.isSliderDown())
        self.play_button.setText("Pause" if playing else "Play")
        self.play_button.setIcon(icon("pause" if playing else "play", COLORS["cursor"]))
        if playing:
            low, high = self.play_bounds()
            here = self.slider_value(self.session.scene.time)
            if not low <= here < high:  # outside the range, or at its end: from its start
                self.go_to_start()
            self._last_step = self._last_picture = self._waiting = 0.0
            self._errors = 0
            self.pacer.reset()
            self.timer.start(0)
            self._set_smooth()
        else:
            self.timer.stop()
            note = self.session.data.between_note() if self.session.data.between else ""
            self._rest()
            if note:
                self.statusMessage.emit(f"Smooth playing: {note}")
            if self.loader is not None:
                self.loader.cancel_ahead()  # the frames read ahead that have not started

    def _tick(self) -> None:
        """Playing goes on whatever happens at a picture: an error is logged, and smooth
        playing turned off by it; after several in a row it stops and says so."""
        try:
            self._play_on()
            if not self.timer.isActive() or self._waiting:
                return  # (stopped, or nothing done yet)
            self._errors = 0
        except Exception:  # noqa: BLE001 (the window goes on)
            self._errors += 1
            log.exception("playing")
            if self._errors >= MOST_ERRORS:
                self.play_button.setChecked(False)
                self.statusMessage.emit("Playing stopped after an error; see the log")
                return
            if self.smooth:
                self.smooth_button.setChecked(False)
                self.statusMessage.emit("Smooth playing failed; see the log")
            if self.play_button.isChecked():
                self.timer.start(100)

    def _wait(self) -> None:
        """A picture is still being made: looked at again in a moment. One that takes long
        is said, and asked for again if it got lost."""
        PERF.count("tick waiting for data")
        now = time.monotonic()
        if not self._waiting:
            self._waiting = now
        elif now - self._waiting > STALLED:
            self._waiting = now
            what = self.waits_for()
            if what:
                self.statusMessage.emit(f"Playing waits for: {what}")
        self.timer.start(4)

    def _play_on(self) -> None:
        if not self.play_button.isChecked():
            return
        if self.slider.isSliderDown():
            # the user holds the slider: playing waits and goes on from where it is let go
            self.timer.start(20)
            return
        if self.busy():
            self._wait()
            return
        self._waiting = 0.0
        interval = 1.0 / max(self.fps.value(), 1)
        if self.smooth:
            interval = 1.0 / SMOOTH_FPS
        elif self.has_frames:
            # few frames read ahead (each cut from a volume, say): as fast as they come,
            # steadily, not a burst of the few that are there and then a long pause
            shown = self.frame_of(self.session.scene.time)
            ready = self._ready_ahead(shown)
            self.pacer.note(shown, ready)
            low, high = self.play_bounds()
            left = (high - shown) if not self.repeat_button.isChecked() else None
            reading = self.loader is not None and self.loader.busy > 0
            interval = self.pacer.interval(interval, ready, reading, left, self._asked)
        wait = self._last_step + interval - time.monotonic()
        if wait > 0.002:
            self.timer.start(max(int(wait * 1000), 1))
            return
        self._last_step = time.monotonic()
        self._advance()
        self.timer.start(max(int(interval * 1000) - 2, 1))

    def _ready_ahead(self, shown: int) -> int:
        """Frames after the one shown that are read already (up to what the pacer
        needs to know)."""
        if not len(self.times):
            return 0
        start = shown - self.first_frame + 1
        try:
            return _ready_count(
                self.session.data, self.session.data.shown_items(), self.times, start,
                self.pacer.enough,
            )  # fmt: skip
        except (KeyError, ValueError):  # an item removed meanwhile
            return self.pacer.enough

    def _advance(self) -> None:
        if self.busy() or self.slider.isSliderDown():
            return  # wait until the current frame is on screen, or the slider is let go
        PERF.count("frames advanced")
        low, high = self.play_bounds()
        if self.smooth:
            self._advance_smoothly(self.time_of(low), self.time_of(high))
            return
        if self.has_frames:
            frame = self.frame_of(self.session.scene.time) + 1
            if frame > high or frame < low:
                if not self.repeat_button.isChecked():
                    self.play_button.setChecked(False)  # once through: stop at the end
                    return
                frame = low
            self.go_to_frame(frame)
            if self.loader is not None:
                asked = self.loader.prefetch(
                    self.session.data.shown_items(),
                    self.session.scene.time,
                    frames_ahead=_frames_ahead(self.fps.value(), high - low + 1),
                    times=self.times,
                )
                self._asked = min(asked, self.loader.queue) if asked else None
            return
        step = self.end_time / STEPS * 2
        time = self.session.scene.time + step
        if time > self.time_of(high) + 1e-9:
            if not self.repeat_button.isChecked():
                self.play_button.setChecked(False)
                return
            time = self.time_of(low)
        self.session.set_time(time)

    # ------------------------------------------------------------- smooth playing
    @property
    def smooth(self) -> bool:
        """Playing goes between the outputs, at :attr:`speed` times the real speed."""
        return self.smooth_button.isChecked() and self.has_frames and self.unit == "s"

    def _toggle_smooth(self, on: bool) -> None:
        self.fps.setVisible(not on)
        self.speed.setVisible(on)
        if not on and self.play_button.isChecked():
            self._rest()
        self._last_picture = 0.0
        self.pacer.reset()
        self._set_smooth()
        if on:
            self.statusMessage.emit(
                " ".join([f"Smooth playing at {self._speed_text()}.", *advice(self.session)])
            )

    def _offer_speeds(self) -> None:
        """The menu of the smooth button: the speeds in words."""
        self.speeds.clear()
        for value, name in speeds(self._fit):
            action = self.speeds.addAction(name)
            action.setCheckable(True)
            action.setChecked(self.smooth and abs(self.speed.value() / value - 1) < 1e-6)
            action.triggered.connect(lambda _, v=value: self.play_smoothly(v))

    def play_smoothly(self, speed: float) -> None:
        """Smooth playing at a speed (chosen in the menu: also switched on by it)."""
        self.speed.setValue(speed)
        if self.smooth_button.isChecked():
            self.statusMessage.emit(f"Smooth playing at {self._speed_text()}.")
        self.smooth_button.setChecked(True)

    def _fit_speed(self) -> None:
        """The speed that suits the outputs, when these are others than before: the real
        one for waves, more where they are minutes or hours apart (it would stand still),
        less for a run over in a second."""
        interval, duration = self._output_step(), None
        if len(self.times) > 1:
            duration = float(self.times[-1] - self.times[0])
        fit = fitting_speed(interval, duration)
        if fit != self._fit:
            self._fit = fit
            self.speed.setValue(fit)
        text = "Speed of smooth playing: 1 × is real, 0.5 × slow motion"
        if interval and self.unit == "s":
            text += f"\nAn output every {span(interval)}: {fit:g} × suits this run"
        self.speed.setToolTip(text)

    def _output_step(self) -> float | None:
        steps = np.diff(self.times)
        steps = steps[steps > 0]
        return float(np.median(steps)) if len(steps) else None

    def _speed_text(self) -> str:
        """ "2000 × the real speed: an output every 10 min, all of it in 12 s"."""
        speed = self.speed.value()
        text = f"{speed:g} × the real speed" if speed != 1 else "the real speed"
        interval = self._output_step()
        if interval:
            low, high = (self.time_of(v) for v in self.play_bounds())
            text += f": an output every {span(interval)}, all in {span((high - low) / speed)}"
        return text

    def _set_smooth(self) -> None:
        """Tell the data what the views draw: between the outputs only while it plays
        (the spray keeps its pace when it pauses)."""
        data = self.session.data
        if not self.smooth:
            data.smooth, data.between = 0.0, False
        elif self.play_button.isChecked() and not data.between:
            data.start_between(self.speed.value() / SMOOTH_FPS)
        else:
            data.smooth = self.speed.value() / SMOOTH_FPS

    def _rest(self) -> None:
        """Smooth playing pauses: the nearest output."""
        data = self.session.data
        if data.between:
            data.between = False
            if self.has_frames:
                self.go_to_frame(self.frame_of(self.session.scene.time))

    def _advance_smoothly(self, low: float, high: float) -> None:
        """The next picture: as far on as the time since the last one says, in steps of
        1 / SMOOTH_FPS. A computer that cannot keep up leaves pictures out; not so many
        that it is no longer smooth (three to an output at least, or some eight a
        second): it plays slower then."""
        now = time.monotonic()
        step = self.speed.value() / SMOOTH_FPS
        usual = self._output_step() or step
        late = (now - self._last_picture) * SMOOTH_FPS if self._last_picture else 1.0
        count = min(max(round(late), 1), max(int(usual / (3 * step)), 3))
        self._last_picture = now
        here = self.session.scene.time
        when = here + count * step
        if when > high + 1e-9 or here < low - 1e-9:
            if here < high - 1e-9 and here >= low:
                when = high  # the last output of the range, itself
            elif self.repeat_button.isChecked():
                when = low
            else:
                self.play_button.setChecked(False)
                return
        after = int(np.searchsorted(self.times, when + 1e-9))
        if 0 < after < len(self.times):
            if self.times[after] - self.times[after - 1] > GAP * usual:
                if when > self.times[after - 1] + 1e-9:
                    # outputs missing here: on with the next one there is
                    at_edge = here >= self.times[after - 1] - 1e-9
                    when = self.times[after if at_edge else after - 1]
        self.session.set_time(float(when))
        ahead = max(4, SMOOTH_FPS // (2 * count))
        coming = when + step * count * np.arange(1, ahead + 1)
        coming = coming[coming <= high + 1e-9]
        if self.loader is not None and len(coming):
            self.loader.prefetch(
                self.session.data.shown_items(), float(when), frames_ahead=ahead, times=coming
            )


def _ready_count(data, items: list[str], times, start: int, most: int) -> int:
    """How many frames from ``start`` on (indices into ``times``) are read for every
    item, one after the other (or could not be read: playing goes past those)."""
    count = 0
    for index in range(start, min(start + most, len(times))):
        when = float(times[index])
        for item_id in items:
            key = data.frame_key(item_id, when)
            if key is not None and key not in data.cache and not _failed(data, key):
                return count  # (a frame that could not be read is not waited for)
        count += 1
    return count


def _failed(data, key) -> bool:
    failed = getattr(data, "frame_failed", None)
    return bool(failed is not None and failed(key))


def _frames_ahead(fps: int, in_range: int = 0) -> int:
    """Frames to read ahead while playing: a quarter second at least, as many as the
    memory use mode asks for (low memory: only those; performance: the whole play
    range). The loader reads no further than the frame budget holds."""
    from lagoonviz.core import memory

    use = memory.current()
    if use.play_all and in_range:
        return max(in_range, use.play_ahead)
    return use.play_ahead if use.mode == "low memory" else max(use.play_ahead, fps // 4)
