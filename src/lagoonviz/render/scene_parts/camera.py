# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The camera: framing, turning, panning, plan and 2D views."""

from __future__ import annotations

import math

import numpy as np

from lagoonviz.render.scene_parts.common import (
    FACING_SHARE,
    FRAME_MARGIN,
    PLAN_DEPTH,
    STYLES,
    VIEWS,
    _corners,
    _fov_distance,
    _north_angle,
    _quaternion_product,
    _update_buffer,
)


class CameraPart:
    """A part of :class:`SceneRenderer` (module doc)."""

    # ------------------------------------------------------------- camera
    def bounds(self, visible_only: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
        """(low, high) corners of the shown data, from the vertex arrays (finite values).

        Computed here rather than by pygfx, so hidden items, markers, gauges and the
        lights never change what "frame all" shows.
        """
        lows, highs = [], []
        for shown in self._shown.values():
            if visible_only and not shown.mesh.visible:
                continue
            if shown.low is None:
                shown.low, shown.high = _corners(shown.mesh.geometry.positions.data)
            if shown.low is not None:
                lows.append(shown.low)
                highs.append(shown.high)
        for item_id, (low, high) in self._setup_bounds.items():
            group = self._setup.get(item_id)
            if group is not None and (group.visible or not visible_only):
                lows.append(low)
                highs.append(high)
        if not lows:
            return None
        return np.min(lows, axis=0).astype(float), np.max(highs, axis=0).astype(float)

    def frame(self, view: str = "perspective") -> None:
        """Point the camera at everything visible from a named direction (from the
        top: the model's x to the right, its y up the screen, also for a model turned
        on the map; :meth:`point_north` turns it north up)."""
        direction, up = VIEWS[view]
        corners = self.bounds() or self.bounds(visible_only=False)
        if corners is None:
            return  # nothing to frame
        low, high = corners
        centre = (low + high) / 2
        radius = max(float(np.linalg.norm(high - low)) / 2, 1e-6)
        try:
            self.camera.show_object((*centre, radius), view_dir=direction, up=up)
        except (ValueError, TypeError):
            return
        self._fit_box(low, high, centre, np.asarray(direction, dtype=float))
        self._keep_z_up()
        self._framed = True

    def _fit_box(self, low, high, centre, direction) -> None:
        """Widen the view where the data's box does not fit.

        pygfx frames the bounding sphere into the mean of width and height, which in a
        wide window leaves the height short: a tall scene (strong vertical
        exaggeration) was cut off at the top and bottom. Flat scenes keep the view
        they had. Perspective is taken into account (the near side looks larger).
        """
        corners = np.array(
            [
                (x, y, z)
                for x in (low[0], high[0])
                for y in (low[1], high[1])
                for z in (low[2], high[2])
            ]
        )
        centre = np.asarray(centre, dtype=float)
        forward = direction / max(float(np.linalg.norm(direction)), 1e-12)
        perspective = float(self.camera.fov) > 0

        def half_seen() -> np.ndarray:
            """Half the width and height the box's corners take on the screen, at the
            distance of the centre (the near side larger in perspective)."""
            inverse = np.asarray(self.camera.world.inverse_matrix, dtype=float)
            seen = corners @ inverse[:3, :3].T + inverse[:3, 3]
            if perspective:
                to_centre = float(np.linalg.norm(np.asarray(self.camera.world.position) - centre))
                depth = np.maximum(-seen[:, 2], 1e-3 * max(to_centre, 1e-9))
                seen = seen[:, :2] * (to_centre / depth)[:, None]
            return np.abs(seen[:, :2]).max(axis=0)

        # the box fits as pygfx framed it: the view stays. Seen in perspective: a view
        # along a long domain (the front, since it looks along x) has its near end
        # larger, and was cut off when only the box's outline was checked
        first = half_seen()
        if (
            2 * FRAME_MARGIN * first[0] <= self.camera.width
            and 2 * FRAME_MARGIN * first[1] <= self.camera.height
        ):
            return
        for _ in range(6):  # moving back changes the perspective a little: repeat
            half = half_seen()
            width = max(float(self.camera.width), 2 * FRAME_MARGIN * float(half[0]))
            height = max(float(self.camera.height), 2 * FRAME_MARGIN * float(half[1]))
            if width <= self.camera.width * 1.0001 and height <= self.camera.height * 1.0001:
                return  # fits
            self.camera.width, self.camera.height = width, height
            extent = 0.5 * (width + height)
            self.camera.world.position = tuple(
                centre - forward * _fov_distance(self.camera.fov) * extent
            )
            self.camera.depth = extent

    def _keep_z_up(self) -> None:
        """pygfx makes the ``up`` of the last named view the axis the view orbits
        about; after the top view that was y, and turning then tipped the scene over.
        Orbiting is always about z, the vertical."""
        try:
            self.camera.world.reference_up = (0.0, 0.0, 1.0)
        except AttributeError:
            pass

    def point_under(self, renderer, position: tuple[float, float]) -> np.ndarray | None:
        """The point of a surface under a position on the screen (logical pixels),
        in the scene's coordinates; None: no surface there (sky, lines)."""
        info = renderer.get_pick_info(tuple(position))
        target = info.get("world_object")
        face, weights = info.get("face_index"), info.get("face_coord")
        if target is None or face is None or weights is None:
            return None
        geometry = getattr(target, "geometry", None)
        indices = getattr(getattr(geometry, "indices", None), "data", None)
        positions = getattr(getattr(geometry, "positions", None), "data", None)
        if indices is None or positions is None:
            return None
        corners = np.asarray(indices).reshape(-1, 3)[int(face)]
        weights = np.asarray(weights, float)[:3]
        point = weights @ np.asarray(positions, float)[corners]
        matrix = np.asarray(target.world.matrix, float)
        point = matrix[:3, :3] @ point + matrix[:3, 3]
        return point if np.isfinite(point).all() else None

    def anchor(self, renderer, screen: tuple[float, float]) -> bool:
        """Put the point the view turns, zooms and pans about onto the surface at a
        point of the screen (the middle of the view): the camera stays where it is
        and the picture does not change. It was the middle of the whole model as
        framed, often far beyond or below what the view looks at: turning swung the
        detail away, moving was too fast for it, zooming closed in on the far point
        by halves and never reached the detail. False: no surface there."""
        point = self.point_under(renderer, screen)
        if point is None:
            return False
        camera = self.camera
        # the pick is of the picture drawn last: right after Frame all or a named
        # view it may still be the one before, its point anywhere in this view
        size = renderer.logical_size
        wanted = (2.0 * screen[0] / size[0] - 1.0, 1.0 - 2.0 * screen[1] / size[1])
        clip = np.asarray(camera.camera_matrix, float) @ np.r_[np.asarray(point, float), 1.0]
        if clip[3] <= 0 or np.abs(clip[:2] / clip[3] - wanted).max() > 0.02:
            return False
        position = np.asarray(camera.world.position, float)
        forward = np.asarray(camera.world.forward, float)
        along = float((np.asarray(point, float) - position) @ forward)
        if not np.isfinite(along) or along <= 0:
            return False
        if float(camera.fov) > 0:
            from pygfx.cameras._perspective import fov_distance_factor

            distance = fov_distance_factor(float(camera.fov))
            if distance <= 0:
                return False
            extent = along / distance
            aspect = float(camera.width) / max(float(camera.height), 1e-12)
            camera.height = 2.0 * extent / (1.0 + aspect)
            camera.width = aspect * camera.height
            camera.depth = extent  # (the near clip plane a hundredth of it)
        else:  # orthographic: the camera itself is the point it turns about
            camera.world.position = tuple(position + forward * along)
        return True

    def pan(self, right: float, up: float) -> None:
        """Move the view sideways and up/down by fractions of what it shows."""
        state = self.camera.get_state()
        extent = float(state.get("width") or 1.0)
        matrix = np.asarray(self.camera.world.matrix, dtype=float)
        axes = matrix[:3, :2] / np.maximum(np.linalg.norm(matrix[:3, :2], axis=0), 1e-12)
        shift = axes @ np.array([right, up]) * extent
        self.camera.world.position = tuple(np.asarray(self.camera.world.position) + shift)

    def frame_once(self, view: str = "perspective") -> None:
        """Frame the scene the first time something is shown."""
        if not self._framed and (self._shown or self._setup_bounds):
            self.frame(view)

    def set_north(self, north) -> bool:
        """Which way north is in model coordinates (a unit (x, y) vector; None: the
        model's y), for :meth:`point_north`. The view keeps the model's axes when
        north becomes known (a case opened: from the top x to the right, y up); when
        north changes after that (the model turned on the map) the camera turns with
        it, so the map stays where it was on the screen and the model turns: in 3D
        about the vertical through the middle of the model, from the top about the
        middle of the view. True if it changed."""
        north = None if north is None else (float(north[0]), float(north[1]))
        if north is not None and abs(north[0]) < 1e-9 and north[1] > 0:
            north = None  # the model's y is north: as without
        if north == self.north:
            self._north_known = True
            return False
        before = _north_angle(self.north)
        self.north = north
        if self._north_known:
            forward = np.asarray(self.camera.world.forward, dtype=float)
            down = abs(abs(forward[2]) - 1.0) < 1e-6
            self._turn_camera(_north_angle(north) - before, self._view_centre() if down else None)
        self._north_known = True
        return True

    def point_north(self) -> None:
        """Turn the view so north (the model's y without a georeference) points up the
        screen: from the top straight up, in 3D away from the viewer, the tilt kept;
        about the point at the middle of the view."""
        nx, ny = self.north if self.north is not None else (0.0, 1.0)
        forward = np.asarray(self.camera.world.forward, dtype=float)
        if abs(abs(forward[2]) - 1.0) < 1e-6:  # straight down: north up the screen
            angle = _north_angle(self.north)
            self.camera.local.rotation = (0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))
            return
        # the screen's up on the ground (for a view from above, where it looks; for a
        # view along the ground, where it looks)
        up = np.asarray(self.camera.world.up, dtype=float)
        heading = up[:2] if np.hypot(*up[:2]) > 1e-3 else forward[:2]
        if np.hypot(*heading) < 1e-9:
            return
        angle = math.atan2(ny, nx) - math.atan2(heading[1], heading[0])
        self._turn_camera(math.remainder(angle, 2 * math.pi), self._view_centre())

    def heading(self) -> float:
        """The view's turn about the vertical, in degrees from 0 to 360: where it
        looks on the ground (from the top: where the screen's up points), from the
        model's y towards its x (clockwise seen from above). 0 from the top: the
        model's y up the screen; 90: its x up."""
        forward = np.asarray(self.camera.world.forward, dtype=float)
        up = np.asarray(self.camera.world.up, dtype=float)
        ahead = up[:2] if np.hypot(*up[:2]) > 1e-3 else forward[:2]
        if np.hypot(*ahead) < 1e-9:
            return 0.0
        return math.degrees(math.atan2(ahead[0], ahead[1])) % 360.0

    def set_heading(self, degrees: float) -> None:
        """Turn the view about the vertical through the middle of the view to a
        :meth:`heading`, the tilt and the distance kept."""
        change = math.remainder(float(degrees) - self.heading(), 360.0)
        self._turn_camera(-math.radians(change), self._view_centre())

    def _view_centre(self) -> np.ndarray:
        """Where the middle of the view meets the level of the middle of the model."""
        corners = self.bounds() or self.bounds(visible_only=False)
        middle = (corners[0] + corners[1]) / 2 if corners is not None else np.zeros(3)
        position = np.asarray(self.camera.local.position, dtype=float)
        forward = np.asarray(self.camera.world.forward, dtype=float)
        if abs(forward[2]) < 1e-6:
            return middle
        reach = (middle[2] - position[2]) / forward[2]
        return position + max(reach, 0.0) * forward if reach > 0 else middle

    def _turn_camera(self, angle: float, pivot=None) -> None:
        """Turn the camera about the vertical through ``pivot`` (default: the middle
        of what is shown)."""
        if abs(angle) < 1e-12:
            return
        if pivot is None:
            corners = self.bounds() or self.bounds(visible_only=False)
            pivot = (corners[0] + corners[1]) / 2 if corners is not None else np.zeros(3)
        pivot = np.asarray(pivot, dtype=float)
        c, s = math.cos(angle), math.sin(angle)
        position = np.asarray(self.camera.local.position, dtype=float) - pivot
        position[:2] = (c * position[0] - s * position[1], s * position[0] + c * position[1])
        self.camera.local.position = tuple(position + pivot)
        turn = np.array([0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)])
        self.camera.local.rotation = tuple(_quaternion_product(turn, self.camera.local.rotation))

    def set_plan(self, on: bool) -> None:
        """2D: the items are flat layers seen from above; the sun's shadows would only
        darken the lower layers, so they are off. The headlamp shines as in the 3D
        view, not straight down."""
        self.plan = bool(on)
        self.sun.cast_shadow = self._shadows(STYLES[self.style_name])
        self._shadow_fit = None
        self._fit_shadow()
        self._place_headlamp()
        self._refresh_stand()  # no stand in 2D
        self._refresh_around()

    def set_two_d(self, on: bool) -> None:
        """Any 2D view (from the top, the front or the side): a drawing straight at
        the items, without the sun's shadows (on a section seen from the side they
        were only diagonal bands)."""
        self.two_d = bool(on)
        self.sun.cast_shadow = self._shadows(STYLES[self.style_name])
        self._shadow_fit = None
        self._fit_shadow()
        self._refresh_around()

    def set_orthographic(self, orthographic: bool) -> None:
        self.camera.fov = 0 if orthographic else 45

    @property
    def orthographic(self) -> bool:
        return self.camera.fov == 0

    # ------------------------------------------------------------- camera state
    def camera_state(self) -> dict:
        """The camera as plain JSON-ready values (saved with the session)."""
        state = self.camera.get_state()
        return {
            key: (np.asarray(value).tolist() if not isinstance(value, bool | str) else value)
            for key, value in state.items()
            if isinstance(value, int | float | bool | str | tuple | list | np.ndarray)
        }

    def set_camera_state(self, state: dict) -> None:
        clean = {k: (tuple(v) if isinstance(v, list) else v) for k, v in state.items()}
        self._north_known = False  # the camera as it was saved, north and all
        try:
            self.camera.set_state(clean)
            if float(self.camera.fov) > 0:
                # the depth of the view as it is (a session saved zoomed in on a
                # detail kept the whole scene's: its near clip plane cut the detail)
                from lagoonviz.render.controls import view_depth

                self.camera.depth = view_depth(self.camera.width, self.camera.height)
            self._keep_z_up()
            self._framed = True
        except (KeyError, TypeError, ValueError):
            self.frame()

    def _camera_state(self) -> tuple:
        camera = self.camera
        return (
            tuple(np.round(np.asarray(camera.world.position, float), 9)),
            tuple(np.round(np.asarray(camera.world.forward, float), 9)),
            float(camera.fov),
        )

    def _towards_camera(self, positions: np.ndarray) -> np.ndarray:
        """Points moved :data:`FACING_SHARE` of their distance towards the camera:
        where they were on the screen (along the line of sight; in parallel
        projection against the view), just in front of the surface they lie on."""
        camera = self.camera
        eye = np.asarray(camera.world.position, np.float64)
        points = np.asarray(positions, np.float64)
        if float(camera.fov) > 0.0:
            moved = points + FACING_SHARE * (eye - points)
        else:
            forward = np.asarray(camera.world.forward, np.float64)
            distance = np.linalg.norm(points - eye, axis=1, keepdims=True)
            moved = points - FACING_SHARE * distance * forward
        return moved.astype(np.float32)

    def face_camera(self) -> None:
        """The lines drawn on a slice, moved towards the camera as it is now (before
        each draw; only when the camera moved). On the slice itself they flickered
        in and out of it; lifted off it by a fixed amount they floated clear of it
        (a long flume) or sank into it (zoomed out)."""
        if not self._facing:
            return
        state = self._camera_state()
        for key, (positions, done) in list(self._facing.items()):
            line = self._contours.get(key)
            if line is None:
                del self._facing[key]
                continue
            if done == state:
                continue
            _update_buffer(line.geometry, "positions", self._towards_camera(positions))
            self._facing[key] = (positions, state)

    def fit_plan_depth(self) -> None:
        """2D from the top: the depth range of the camera over the flat layers alone.

        There every item is a flat layer a few metres over the next (the bed at 0, the
        free surface at 3: manager.PLAN_LAYERS) and its grid and contour lines a few
        centimetres over it. The orthographic camera's own depth range reaches 100
        times the view's size to both sides: kilometres for a large model, which left
        the depth buffer too coarse to tell the lines from their surface, so they
        vanished under it once the view was moved. In 3D the camera's own again."""
        camera = self.camera
        forward = np.asarray(camera.world.forward, dtype=float)
        if self.plan and camera.fov == 0 and forward[2] < -1.0 + 1e-6:
            height = float(camera.world.position[2])
            low, high = PLAN_DEPTH
            wanted = (height - high, height - low)  # distances along the view, down
            if camera.depth_range != wanted:
                camera.depth_range = wanted
            self._plan_depth = True
        elif getattr(self, "_plan_depth", False):
            camera.depth_range = None
            self._plan_depth = False
