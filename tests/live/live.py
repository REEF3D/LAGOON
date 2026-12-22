# Architect: Hans Bihs
"""Driving LAGOON's real 3D view as a person does: the wheel, drags with each
button, a trackpad pinch and keys sent through Qt to the view's canvas, the
picture drawn (a real GPU, or Mesa's software one under a virtual screen), and
what is seen read back: the camera, and which surface lies under a point of the
view (the pick of the picture drawn).

Used by the live tests (tests/live), which need a real 3D view: they are skipped
where LAGOON shows its placeholder (Qt's offscreen platform, LAGOON_NO_GPU). Run
them with ``tools/check_live_view.sh``.
"""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import (
    QKeyEvent,
    QMouseEvent,
    QNativeGestureEvent,
    QPointingDevice,
    QWheelEvent,
)
from PySide6.QtWidgets import QApplication

#: a notch of a mouse wheel (Qt's angle delta)
NOTCH = 120


class LiveView:
    """The 3D view of a main window, driven and read."""

    def __init__(self, window):
        self.window = window
        self.viewport = window.viewport
        self.canvas = self.viewport.canvas
        self.view = self.viewport.view
        self.camera = self.view.camera

    # ------------------------------------------------------------- time
    def settle(self, rounds: int = 6) -> None:
        """Let Qt and the canvas deliver what was sent, and draw the picture."""
        app = QApplication.instance()
        for _ in range(rounds):
            app.processEvents()
            time.sleep(0.005)
        self.deliver()
        self.canvas.force_draw()
        app.processEvents()

    def deliver(self) -> None:
        """Hand the input sent so far to the view now (rendercanvas holds it until
        its next round, which a forced draw does not start), in the order sent."""
        QApplication.instance().processEvents()
        process = getattr(self.canvas, "_process_events", None)
        if process is not None:
            process()

    def wait_for_data(self, timeout: float = 60.0) -> None:
        """Until every item's frame is shown."""
        app = QApplication.instance()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            app.processEvents()
            if not self.viewport.busy and not self.view.is_empty:
                self.settle()
                return
            time.sleep(0.02)
        raise TimeoutError("the 3D view did not show the data")

    def wait_for_foam(self, timeout: float = 60.0) -> None:
        """Until the Sea look's white water for the time shown is there."""
        end = time.monotonic() + timeout
        while self.viewport._foam_busy:
            if time.monotonic() > end:
                raise TimeoutError("no white water")
            QApplication.instance().processEvents()
            time.sleep(0.02)
        self.settle()

    # ------------------------------------------------------------- places
    @property
    def size(self) -> tuple[float, float]:
        return float(self.canvas.width()), float(self.canvas.height())

    @property
    def middle(self) -> tuple[float, float]:
        w, h = self.size
        return 0.5 * w, 0.5 * h

    def at(self, fx: float, fy: float) -> tuple[float, float]:
        """A point of the view by fractions of its width and height."""
        w, h = self.size
        return fx * w, fy * h

    # ------------------------------------------------------------- input
    def _send(self, event) -> None:
        QApplication.instance().sendEvent(self.canvas, event)

    def wheel(self, notches: float, where=None, modifiers=Qt.NoModifier) -> None:
        """The wheel turned (positive: away from the person, zoom in)."""
        x, y = where or self.middle
        pos = QPointF(x, y)
        self._send(
            QWheelEvent(
                pos,
                QPointF(self.canvas.mapToGlobal(pos.toPoint())),
                QPoint(0, 0),
                QPoint(0, int(round(notches * NOTCH))),
                Qt.NoButton,
                modifiers,
                Qt.NoScrollPhase,
                False,
            )
        )
        self.settle(3)

    def zoom(self, notches: int, where=None) -> None:
        """One notch at a time (as a wheel turns)."""
        step = 1 if notches > 0 else -1
        for _ in range(abs(int(notches))):
            self.wheel(step, where)
        self.settle()

    def drag(
        self, start, end, button=Qt.LeftButton, modifiers=Qt.NoModifier, steps=8, flick=False
    ) -> None:
        """Press, move in steps, release; ``flick``: all at once, nothing drawn in
        between (a quick throw: the move eases out after the release)."""
        start, end = np.asarray(start, float), np.asarray(end, float)

        def mouse(kind, point, buttons, which=Qt.NoButton):
            pos = QPointF(float(point[0]), float(point[1]))
            glob = QPointF(self.canvas.mapToGlobal(pos.toPoint()))
            self._send(QMouseEvent(kind, pos, glob, which, buttons, modifiers))

        mouse(QEvent.Type.MouseButtonPress, start, button, button)
        if not flick:
            self.settle(2)
        for k in range(1, steps + 1):
            mouse(QEvent.Type.MouseMove, start + (end - start) * k / steps, button)
            if not flick:
                self.settle(1)
        mouse(QEvent.Type.MouseButtonRelease, end, Qt.NoButton, button)
        if flick:
            self.deliver()  # thrown: the move eases out over the pictures to come
        else:
            self.settle()

    def click(self, where=None, button=Qt.LeftButton) -> None:
        self.drag(where or self.middle, where or self.middle, button, steps=1)

    def key(self, key, modifiers=Qt.NoModifier, text: str | None = None) -> None:
        """A key pressed and let go (its text as a keyboard sends it: "1", "p")."""
        if text is None:
            code = int(key)
            text = chr(code).lower() if 0x20 <= code < 0x7F else ""
        for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            self._send(QKeyEvent(kind, key, modifiers, text))
        self.settle()

    def pinch(self, value: float, where=None) -> None:
        """A trackpad pinch (macOS: a native zoom gesture; > 0 apart: zoom in)."""
        x, y = where or self.middle
        pos = QPointF(x, y)
        glob = QPointF(self.canvas.mapToGlobal(pos.toPoint()))
        self._send(
            QNativeGestureEvent(
                Qt.NativeGestureType.ZoomNativeGesture,
                QPointingDevice.primaryPointingDevice(),
                2,
                pos,
                pos,
                glob,
                value,
                QPointF(0.0, 0.0),
            )
        )
        self.settle()

    # ------------------------------------------------------------- what is seen
    def surface_at(self, where=None) -> np.ndarray | None:
        """The model point of the surface under a point of the view (None: none),
        from the picture drawn (pygfx's pick: the triangle hit and where in it); read
        here, not with LAGOON's own code, which these tests are to check."""
        self.settle(1)
        x, y = where or self.middle
        info = self.viewport.renderer.get_pick_info((x, y))
        target, face = info.get("world_object"), info.get("face_index")
        weights = info.get("face_coord")
        geometry = getattr(target, "geometry", None)
        if face is None or weights is None or getattr(geometry, "indices", None) is None:
            return None
        corners = np.asarray(geometry.indices.data).reshape(-1, 3)[int(face)]
        local = np.asarray(weights, float)[:3] @ np.asarray(geometry.positions.data, float)[corners]
        matrix = np.asarray(target.world.matrix, float)
        return matrix[:3, :3] @ local + matrix[:3, 3]

    def seen(self, grid: int = 7) -> float:
        """How much of the view shows the scene: the share of a grid of points over
        it with a surface under them."""
        hits = 0
        for fy in np.linspace(0.1, 0.9, grid):
            for fx in np.linspace(0.1, 0.9, grid):
                if self.surface_at(self.at(fx, fy)) is not None:
                    hits += 1
        return hits / grid**2

    @property
    def forward(self) -> np.ndarray:
        return np.asarray(self.camera.world.forward, float).copy()

    @property
    def position(self) -> np.ndarray:
        return np.asarray(self.camera.world.position, float).copy()

    def where_on_screen(self, point) -> np.ndarray:
        """Where a model point is drawn, in the view's pixels."""
        clip = np.asarray(self.camera.camera_matrix, float) @ np.r_[np.asarray(point, float), 1.0]
        ndc = clip[:2] / clip[3]
        w, h = self.size
        return np.array([(ndc[0] + 1) * 0.5 * w, (1 - ndc[1]) * 0.5 * h])
