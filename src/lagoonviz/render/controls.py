# SPDX-License-Identifier: GPL-3.0-or-later
"""Mouse controls of the 3D view: orbiting without a lock at the poles, and a 2D mode.

pygfx's OrbitController stops the camera 1 degree short of straight up and straight
down, so the view cannot be turned over. This one turns freely, all the way round,
about the centre of the view (where "Frame all" and the named views put the middle
of the data; zooming keeps it, panning moves it with the view).

In 2D mode the view only pans and zooms: no rotation at all.

Zooming sets the camera's depth (pygfx's reference size for its clip planes) to the
size of the view, as framing does: pygfx puts the near clip plane at a hundredth of
it, which, kept at the size of the whole scene as framed, cut away what is close to
the camera once the view was zoomed in onto a detail (a pile in a long flume): the
zoom seemed to stop.
"""

from __future__ import annotations

import numpy as np
import pygfx as gfx
import pylinalg as la


def orbit_rotation(
    rotation: np.ndarray, up: np.ndarray, delta_azimuth: float, delta_elevation: float
) -> np.ndarray:
    """New camera rotation (quaternion x, y, z, w) after turning about the world's up
    axis and the camera's own horizontal axis, with no limit on the elevation.

    Upside down (past a pole), the turn about the up axis is reversed, so a drag to
    the right still moves the foreground to the right.
    """
    camera_up = la.vec_transform_quat((0.0, 1.0, 0.0), rotation)
    if float(np.dot(camera_up, up)) < 0.0:
        delta_azimuth = -delta_azimuth
    r_azimuth = la.quat_from_axis_angle(up, -delta_azimuth)
    r_elevation = la.quat_from_axis_angle((1.0, 0.0, 0.0), -delta_elevation)
    return la.quat_mul(r_azimuth, la.quat_mul(rotation, r_elevation))


def view_depth(width: float, height: float) -> float:
    """The depth a perspective camera is given for a view this wide and high: its
    size, as pygfx's framing gives it (the near clip plane a hundredth of it)."""
    return max(0.5 * (float(width) + float(height)), 1e-9)


class FreeOrbitController(gfx.OrbitController):
    """Orbit about the centre of the view, through the poles; or, in 2D mode, only
    pan and zoom."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.locked = False  # 2D: no rotation
        #: called with the event before a press starts a drag (turn, move, zoom):
        #: the 3D view puts the point the view turns about onto what it looks at
        self.before_press = None

    def sync(self) -> None:
        """The camera was moved by LAGOON itself (Frame all, a named view, a key, the
        turn slider, North up, a session's camera, the point put in the middle):
        forget the controller's own copy of the camera and any move still coasting.

        pygfx keeps that copy from the start of the last drag and writes all of it
        back with every change it makes; a zoom after Frame all put the orientation
        from before it back (the view turned and the scene was gone), and a drag
        still easing out undid Frame all."""
        self._actions = {}
        if self._cameras:
            self._last_cam_state = self._cameras[0][0].get_state()

    def zoom_now(self, delta: float, rect) -> None:
        """Zoom by 2 ** ``delta`` from the camera as it is (see :meth:`sync`)."""
        if not self._cameras:
            return
        if not self._actions:
            self._last_cam_state = self._cameras[0][0].get_state()
        self._update_zoom(delta)
        self._update_cameras()

    def handle_event(self, event, viewport):
        if (
            getattr(event, "type", "") == "pointer_down"
            and self.enabled
            and self.before_press is not None
        ):
            try:
                self.before_press(event)
            except Exception:  # noqa: BLE001 (the drag goes on about the old point)
                pass
            self.sync()  # the drag starts from the camera as it is now
        return super().handle_event(event, viewport)

    def _zoom(self, fx, fy, cam_state):
        """pygfx's zoom (the view's width and height, the camera moved in), with the
        depth scaled alike in perspective: the near clip plane follows the camera in
        (and out again), so zooming in on a detail does not cut it away."""
        state = super()._zoom(fx, fy, cam_state)
        if float(cam_state.get("fov", 0.0)) > 0:
            state["depth"] = view_depth(state["width"], state["height"])
        return state

    def _update_rotate(self, delta):
        assert isinstance(delta, tuple) and len(delta) == 2
        if self.locked:
            return
        if self._custom_target is not None:  # not used by LAGOON: keep pygfx's way
            super()._update_rotate(delta)
            return
        state = self._get_camera_state()
        position = np.asarray(state["position"], dtype=float)
        rotation = np.asarray(state["rotation"], dtype=float)
        up = np.asarray(state.get("reference_up", (0.0, 0.0, 1.0)), dtype=float)
        new_rotation = orbit_rotation(rotation, up, *delta)
        # keep the point at the centre of the view where it is
        before = self._get_target_vec(state, rotation=rotation)
        after = self._get_target_vec(state, rotation=new_rotation)
        self._set_camera_state({"position": position + before - after, "rotation": new_rotation})
