# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Lines, points, gauges, the set-up, outlines, contours and vectors over the results."""

from __future__ import annotations

import numpy as np
import pygfx as gfx

from lagoonviz.core.colormaps import colors
from lagoonviz.core.data.manager import (
    ContourLines,
    DisplaySurface,
    GaugeMarks,
    Trails,
    VectorArrows,
)
from lagoonviz.render.scene_parts.common import (
    HIGHLIGHT,
    ISO_LINE_WIDTH,
    STYLES,
    _corners,
    _label,
    _rgba,
    _Shown,
    _update_buffer,
)


class OverlaysPart:
    """A part of :class:`SceneRenderer` (module doc)."""

    def _update_lines(self, kind: str, shown: DisplaySurface) -> None:
        """Mooring lines and other segment data, drawn as screen-space lines.

        Line colours are computed here (one RGBA per vertex), which works the same
        on every pygfx version.
        """
        if not len(shown.segments):
            self.remove(shown.item_id)  # no lines at this time
            return
        order = shown.segments.astype(np.int64).ravel()
        positions = np.ascontiguousarray(shown.positions[order], dtype=np.float32)
        if shown.values is not None:
            rgba = colors(shown.values[order], shown.colormap, shown.vmin, shown.vmax, shown.bands)
        else:
            rgba = np.tile(np.array(_rgba(shown.color), np.float32), (order.size, 1))
        rgba = np.ascontiguousarray(rgba, dtype=np.float32)
        rgba[:, 3] = shown.opacity
        current = self._shown.get(shown.item_id)
        if current is not None and isinstance(current.mesh, gfx.Line):
            geometry = current.mesh.geometry
            if not (
                _update_buffer(geometry, "positions", positions)
                and _update_buffer(geometry, "colors", rgba)
            ):
                self.content.remove(current.mesh)
                current = None
        elif current is not None:
            self.content.remove(current.mesh)
            current = None
        if current is None:
            material = gfx.LineSegmentMaterial(thickness=shown.line_width, color_mode="vertex")
            line = gfx.Line(gfx.Geometry(positions=positions, colors=rgba), material)
            self.content.add(line)
            current = _Shown(line, kind, shown.colormap, shown.segments, shown.values is not None)
            self._shown[shown.item_id] = current
        current.mesh.material.thickness = shown.line_width
        current.low, current.high = _corners(positions)
        current.mesh.visible = shown.visible

    def _update_points(self, kind: str, shown: DisplaySurface) -> None:
        """Particles: one screen-space point each, coloured per point."""
        positions = np.ascontiguousarray(shown.positions, dtype=np.float32)
        if not len(positions):
            self.remove(shown.item_id)  # no particles at this time
            return
        if shown.values is not None:
            rgba = colors(shown.values, shown.colormap, shown.vmin, shown.vmax, shown.bands)
        else:
            rgba = np.tile(np.array(_rgba(shown.color), np.float32), (len(positions), 1))
        rgba = np.ascontiguousarray(rgba, dtype=np.float32)
        rgba[:, 3] = shown.opacity
        sizes = shown.point_sizes
        if sizes is not None and len(sizes) != len(positions):
            sizes = None
        current = self._shown.get(shown.item_id)
        if current is not None and isinstance(current.mesh, gfx.Points):
            geometry = current.mesh.geometry
            by_radius = getattr(current.mesh.material, "size_mode", "uniform") == "vertex"
            if (
                by_radius != (sizes is not None)
                or not _update_buffer(geometry, "positions", positions)
                or not _update_buffer(geometry, "colors", rgba)
                or (sizes is not None and not _update_buffer(geometry, "sizes", sizes))
            ):
                self.content.remove(current.mesh)
                current = None
        elif current is not None:
            self.content.remove(current.mesh)
            current = None
        if current is None:
            if sizes is not None:  # each particle its size in the model
                material = gfx.PointsMaterial(
                    color_mode="vertex", size_mode="vertex", size_space="world"
                )
                geometry = gfx.Geometry(
                    positions=np.array(positions), colors=np.array(rgba), sizes=np.array(sizes)
                )
            else:
                material = gfx.PointsMaterial(size=shown.point_size, color_mode="vertex")
                geometry = gfx.Geometry(positions=np.array(positions), colors=np.array(rgba))
            try:
                material.pick_write = True
            except AttributeError:
                pass
            points = gfx.Points(geometry, material)
            self.content.add(points)
            current = _Shown(points, kind, shown.colormap, None, shown.values is not None)
            self._shown[shown.item_id] = current
        if sizes is None:
            current.mesh.material.size = shown.point_size
        current.low, current.high = _corners(positions)
        current.mesh.visible = shown.visible

    def set_marker(self, point: tuple[float, float, float] | None) -> None:
        """Show (or hide) the Probe tool's point: a small white cross with a dark
        edge, a fixed size on screen and drawn on top, so it stays visible at any zoom
        and on any colour."""
        if point is None:
            if self._marker is not None:
                self._marker.visible = False
            return
        if self._marker is None:
            try:
                material = gfx.PointsMarkerMaterial(
                    marker="plus", size=15, color="#ffffff", edge_color="#202020", edge_width=1.5
                )
            except (AttributeError, TypeError, ValueError):  # an older pygfx
                material = gfx.PointsMaterial(size=9, color="#ffffff")
            for name, value in (("depth_test", False), ("render_queue", 4000)):
                try:
                    setattr(material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
            self._marker = gfx.Points(
                gfx.Geometry(positions=np.zeros((1, 3), np.float32)), material
            )
            self.scene.add(self._marker)
        _update_buffer(self._marker.geometry, "positions", np.array([point], np.float32))
        self._marker.visible = True

    def update_gauges(self, marks: GaugeMarks) -> None:
        """Wave gauges as thin staffs with a dot at the water, in their plot colours.

        The dots are drawn on top, like the Probe marker, so a gauge behind a wave
        crest is still found.
        """
        rgba = np.array([_rgba(c) for c in marks.colors], np.float32).reshape(-1, 4)
        staff_positions = np.array(marks.staffs.reshape(-1, 3), np.float32)
        staff_colors = np.array(np.repeat(rgba, 2, axis=0), np.float32)
        wet = np.isfinite(marks.dots[:, 2])
        dot_positions = np.array(marks.dots[wet], np.float32)
        dot_colors = np.array(rgba[wet], np.float32)
        group = self._gauges.get(marks.item_id)
        if group is not None and len(group.children) == (2 if wet.any() else 1):
            # while playing only the dots move: update the buffers in place
            staffs, *dots = group.children
            if (
                _update_buffer(staffs.geometry, "positions", staff_positions)
                and _update_buffer(staffs.geometry, "colors", staff_colors)
                and all(
                    _update_buffer(d.geometry, "positions", dot_positions)
                    and _update_buffer(d.geometry, "colors", dot_colors)
                    for d in dots
                )
            ):
                group.visible = marks.visible
                return
        self.remove_gauges(marks.item_id)
        group = gfx.Group()
        group.visible = marks.visible
        line_material = gfx.LineSegmentMaterial(thickness=2.5, color_mode="vertex")
        if not len(marks.dots):
            # a free surface line lies on the water it describes: draw it on top
            for name, value in (("depth_test", False), ("render_queue", 3900)):
                try:
                    setattr(line_material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
        staffs = gfx.Line(
            gfx.Geometry(positions=staff_positions, colors=staff_colors), line_material
        )
        group.add(staffs)
        if wet.any():
            material = gfx.PointsMaterial(size=11, color_mode="vertex")
            for name, value in (("depth_test", False), ("render_queue", 3900)):
                try:
                    setattr(material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
            dots = gfx.Points(gfx.Geometry(positions=dot_positions, colors=dot_colors), material)
            group.add(dots)
        self.scene.add(group)
        self._gauges[marks.item_id] = group

    def update_setup(self, marks) -> None:
        """The signs of a "Case set-up" item (:class:`SetupMarks`): thin lines and dots in
        their colours, faint areas (the still water, relaxation zones), and labels
        that keep their size on screen. Drawn again whenever the set-up changes."""
        self.remove_setup(marks.item_id)
        group = gfx.Group()
        group.visible = marks.visible
        corners = []
        for color, triangles in marks.faces:
            positions = np.ascontiguousarray(triangles.reshape(-1, 3), np.float32)
            indices = np.arange(len(positions), dtype=np.uint32).reshape(-1, 3)
            material = gfx.MeshBasicMaterial(color=color, opacity=0.16, side="both")
            for name, value in (("alpha_mode", "blend"), ("depth_write", False)):
                try:
                    setattr(material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
            group.add(gfx.Mesh(gfx.Geometry(positions=positions, indices=indices), material))
        for color, triangles in marks.bodies:
            positions = np.ascontiguousarray(triangles.reshape(-1, 3), np.float32)
            indices = np.arange(len(positions), dtype=np.uint32).reshape(-1, 3)
            material = gfx.MeshPhongMaterial(color=color, flat_shading=True)
            group.add(gfx.Mesh(gfx.Geometry(positions=positions, indices=indices), material))
        for color, segments in marks.lines:
            positions = np.ascontiguousarray(segments.reshape(-1, 3), np.float32)
            corners.append(positions)
            material = gfx.LineSegmentMaterial(thickness=1.8, color=color)
            group.add(gfx.Line(gfx.Geometry(positions=positions), material))
        for color, points in marks.points:
            positions = np.ascontiguousarray(points.reshape(-1, 3), np.float32)
            corners.append(positions)
            group.add(
                gfx.Points(
                    gfx.Geometry(positions=positions), gfx.PointsMaterial(size=7, color=color)
                )
            )
        for text, where, color in marks.labels:
            label = _label(text, where, color)
            if label is not None:
                group.add(label)
        if marks.highlight is not None:  # the command selected in the editor, on top
            segments, points = marks.highlight
            for name, positions in (("lines", segments), ("points", points)):
                if not len(positions):
                    continue
                positions = np.ascontiguousarray(positions.reshape(-1, 3), np.float32)
                corners.append(positions)
                if name == "lines":
                    material = gfx.LineSegmentMaterial(thickness=4.0, color=HIGHLIGHT)
                    shape = gfx.Line(gfx.Geometry(positions=positions), material)
                else:
                    material = gfx.PointsMaterial(size=13, color=HIGHLIGHT)
                    shape = gfx.Points(gfx.Geometry(positions=positions), material)
                for key, value in (("depth_test", False), ("render_queue", 3900)):
                    try:
                        setattr(material, key, value)
                    except (AttributeError, ValueError, TypeError):
                        pass
                group.add(shape)
        self.scene.add(group)
        self._setup[marks.item_id] = group
        if corners:
            every = np.concatenate(corners)
            every = every[np.isfinite(every).all(axis=1)]
            if len(every):
                self._setup_bounds[marks.item_id] = (every.min(axis=0), every.max(axis=0))

    def remove_setup(self, item_id: str) -> None:
        group = self._setup.pop(item_id, None)
        self._setup_bounds.pop(item_id, None)
        if group is not None:
            self.scene.remove(group)

    @property
    def setup_ids(self) -> list[str]:
        return list(self._setup)

    def update_background(self, shown) -> None:
        """A background map item (:class:`BackgroundMap`): its image on a horizontal
        rectangle in model coordinates, unlit, under the results."""
        positions, triangles, uv = shown.mesh()
        current = self._backgrounds.get(shown.item_id)
        if current is not None and current[1] == id(shown.image):
            mesh = current[0]
            if (
                _update_buffer(mesh.geometry, "positions", positions)
                and _update_buffer(mesh.geometry, "texcoords", uv)
                and _update_buffer(mesh.geometry, "indices", triangles)
            ):
                self._background_material(mesh.material, shown.opacity)
                mesh.visible = shown.visible
                return
        self.remove_background(shown.item_id)
        image = np.ascontiguousarray(shown.image, np.uint8)
        try:
            texture = gfx.Texture(image, dim=2, generate_mipmaps=True)
        except TypeError:  # older pygfx
            texture = gfx.Texture(image, dim=2)
        try:
            texture_map = gfx.TextureMap(
                texture, filter="linear", mipmap_filter="linear", wrap="clamp"
            )
        except (AttributeError, TypeError):
            texture_map = texture
        material = gfx.MeshBasicMaterial(map=texture_map, side="both")
        self._background_material(material, shown.opacity)
        geometry = gfx.Geometry(
            positions=np.array(positions, np.float32),
            indices=np.array(triangles, np.uint32),
            texcoords=np.array(uv, np.float32),
        )
        mesh = gfx.Mesh(geometry, material)
        mesh.visible = shown.visible
        mesh.receive_shadow = False
        mesh.cast_shadow = False
        self.scene.add(mesh)
        self._backgrounds[shown.item_id] = (mesh, id(shown.image))

    @staticmethod
    def _background_material(material, opacity: float) -> None:
        material.opacity = float(opacity)
        for name, value in (("alpha_mode", "blend" if opacity < 1.0 else "solid"),):
            try:
                setattr(material, name, value)
            except (AttributeError, ValueError, TypeError):
                pass

    def remove_background(self, item_id: str) -> None:
        found = self._backgrounds.pop(item_id, None)
        if found is not None:
            self.scene.remove(found[0])

    @property
    def background_ids(self) -> list[str]:
        return list(self._backgrounds)

    def set_outline(self, corners: np.ndarray | None, color: str = HIGHLIGHT) -> None:
        """A closed outline of four corners drawn over everything (the domain being
        drawn in the set-up), or None for none."""
        if corners is None or len(corners) < 2:
            if self._outline is not None:
                self.scene.remove(self._outline)
                self._outline = None
            return
        ring = np.asarray(corners, np.float32).reshape(-1, 3)
        ring = np.concatenate([ring, ring[:1]])
        segments = np.ascontiguousarray(np.repeat(ring, 2, axis=0)[1:-1])  # a, b, b, c, ...
        if self._outline is not None and _update_buffer(
            self._outline.geometry, "positions", segments
        ):
            return
        if self._outline is not None:
            self.scene.remove(self._outline)
        material = gfx.LineSegmentMaterial(thickness=2.5, color=color)
        for name, value in (("depth_test", False), ("render_queue", 3950)):
            try:
                setattr(material, name, value)
            except (AttributeError, ValueError, TypeError):
                pass
        self._outline = gfx.Line(gfx.Geometry(positions=segments), material)
        self.scene.add(self._outline)

    def set_sketch(
        self,
        segments: np.ndarray | None,
        points: np.ndarray | None = None,
        color: str = HIGHLIGHT,
        point_size: float = 11.0,
    ) -> None:
        """Lines (n, 2, 3) and dots (m, 3) drawn over everything, in one colour (a
        river bank being dragged); None for none."""
        if self._sketch is not None:
            self.scene.remove(self._sketch)
            self._sketch = None
        if segments is None and points is None:
            return
        group = gfx.Group()
        line_material = gfx.LineSegmentMaterial(thickness=2.0, color=color)
        dot_material = gfx.PointsMaterial(size=point_size, color=color)
        for material, queue in ((line_material, 3950), (dot_material, 4000)):
            for name, value in (("depth_test", False), ("render_queue", queue)):
                try:
                    setattr(material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
        if segments is not None and len(segments):
            positions = np.ascontiguousarray(np.asarray(segments, np.float32).reshape(-1, 3))
            group.add(gfx.Line(gfx.Geometry(positions=positions), line_material))
        if points is not None and len(points):
            positions = np.ascontiguousarray(np.asarray(points, np.float32).reshape(-1, 3))
            group.add(gfx.Points(gfx.Geometry(positions=positions), dot_material))
        self.scene.add(group)
        self._sketch = group

    def plan_point(
        self, x: float, y: float, size: tuple[float, float]
    ) -> tuple[float, float] | None:
        """The model point (x, y) under a point of the view (pixels from the top left)
        in the 2D top view; None in any other view."""
        camera = self.camera
        if float(getattr(camera, "fov", 0.0) or 0.0) > 0:
            return None  # perspective: no plan to map to (orthographic is fov 0)
        direction = np.asarray(camera.world.forward, dtype=float)
        if abs(abs(direction[2]) - 1.0) > 1e-6:
            return None
        width, height = float(camera.width), float(camera.height)
        aspect = size[0] / max(size[1], 1)
        if width / max(height, 1e-12) < aspect:
            width = height * aspect
        else:
            height = width / aspect
        zoom = float(getattr(camera, "zoom", 1.0) or 1.0)
        width, height = width / zoom, height / zoom
        # the camera's own right and up (a 2D view may be turned about the vertical)
        try:
            right = np.asarray(camera.world.right, dtype=float)[:2]
            up = np.asarray(camera.world.up, dtype=float)[:2]
        except AttributeError:  # older pygfx: the 2D top view is not turned
            right, up = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        centre = np.asarray(camera.world.position, dtype=float)[:2]
        u = (x / max(size[0], 1) - 0.5) * width
        v = (0.5 - y / max(size[1], 1)) * height
        point = centre + u * right + v * up
        return float(point[0]), float(point[1])

    def remove_gauges(self, item_id: str) -> None:
        group = self._gauges.pop(item_id, None)
        if group is not None:
            self.scene.remove(group)

    @property
    def gauge_ids(self) -> list[str]:
        return list(self._gauges)

    def update_contours(self, item_id: str, lines: ContourLines | None) -> None:
        """Contour lines of an item (None or no segments: none), thin and dark."""
        self._update_overlay_lines(item_id, lines, 1.2)

    def update_iso_line(self, item_id: str, line) -> None:
        """A slice's iso-line (None: none), thicker than contour lines, in its colour."""
        self._update_overlay_lines(
            f"{item_id}#isoline", line, ISO_LINE_WIDTH, line.color if line is not None else None
        )

    def update_vectors(self, item_id: str, arrows: VectorArrows | None) -> None:
        """Arrows of an item (None or no segments: none), in their colour (white, black,
        grey) or the look's contour colour."""
        key = f"{item_id}#vectors"
        colour = arrows.color if arrows is not None else None
        if colour is not None:
            self._own_colours[key] = colour
        else:
            self._own_colours.pop(key, None)
            if arrows is not None:
                colour = STYLES[self.style_name].get("contours", "#1e2833")
        self._update_overlay_lines(key, arrows, 1.4, colour)

    def update_lic(self, item_id: str, texture) -> None:
        """An item's flow texture (core.lic.LicTexture; None: none): a mesh over it,
        unlit, the streaks' dark and light blended over the item's colours."""
        current = self._lics.get(item_id)
        if texture is None:
            if current is not None:
                self.scene.remove(current[0])
                del self._lics[item_id]
            return
        if current is not None and current[1] == id(texture.image):
            current[0].visible = texture.visible
            return
        if current is not None:
            self.scene.remove(current[0])
        image = np.ascontiguousarray(texture.image, np.uint8)
        try:
            gpu = gfx.Texture(image, dim=2, generate_mipmaps=True)
        except TypeError:  # older pygfx
            gpu = gfx.Texture(image, dim=2)
        try:
            texture_map = gfx.TextureMap(gpu, filter="linear", mipmap_filter="linear", wrap="clamp")
        except (AttributeError, TypeError):
            texture_map = gpu
        material = gfx.MeshBasicMaterial(map=texture_map, side="both")
        for name, value in (("alpha_mode", "blend"), ("depth_write", False)):
            try:
                setattr(material, name, value)
            except (AttributeError, ValueError, TypeError):
                pass
        geometry = gfx.Geometry(
            positions=np.ascontiguousarray(texture.positions, np.float32),
            indices=np.ascontiguousarray(texture.triangles, np.uint32),
            texcoords=np.ascontiguousarray(texture.texcoords, np.float32),
        )
        mesh = gfx.Mesh(geometry, material)
        mesh.visible = texture.visible
        mesh.receive_shadow = False
        mesh.cast_shadow = False
        self.scene.add(mesh)
        self._lics[item_id] = (mesh, id(texture.image))

    def update_trails(self, item_id: str, trails: Trails | None) -> None:
        """Paths of an item's particles (None or no segments: none), thin, in its colour."""
        self._update_overlay_lines(
            f"{item_id}#trails", trails, 1.0, trails.color if trails is not None else None
        )

    def update_outlines(self, item_id: str, outlines) -> None:
        """Borders of an AMR surface's refined patches (None: none), in their colour; not
        on the Sea look's natural water, where they would lie on it like ropes."""
        self._borders[item_id] = outlines
        shown = self._shown.get(item_id)
        if shown is not None and self._is_sea(shown.mesh.material) and shown.display is not None:
            outlines = outlines if shown.display.values is not None else None
        self._update_overlay_lines(
            f"{item_id}#outlines", outlines, 1.3, outlines.color if outlines is not None else None
        )

    def update_box(self, item_id: str, lines) -> None:
        """A volume's outline, the edges of its box (None: none), in its colour."""
        self._update_overlay_lines(
            f"{item_id}#box", lines, 1.6, lines.color if lines is not None else None
        )

    def update_side_line(self, item_id: str, lines) -> None:
        """A surface's outline in the 2D views from a side (None: none), as wide as
        the item sets it, in its colour."""
        self._update_overlay_lines(
            f"{item_id}#side",
            lines,
            lines.width if lines is not None else 0.0,
            lines.color if lines is not None else None,
        )

    def update_grid_lines(self, item_id: str, lines) -> None:
        """An AMR surface's grid lines (None: none), thinner than its patch outlines."""
        self._update_overlay_lines(
            f"{item_id}#grid", lines, 0.8, lines.color if lines is not None else None
        )

    def _update_overlay_lines(
        self, key: str, lines, thickness: float, color: str | None = None
    ) -> None:
        line = self._contours.get(key)
        if lines is None or not lines.segments.size:
            if line is not None:
                self.scene.remove(line)
                del self._contours[key]
            self._facing.pop(key, None)
            return
        positions = np.array(lines.segments.reshape(-1, 3), np.float32)
        if getattr(lines, "facing", False):
            self._facing[key] = (positions, self._camera_state())
            positions = self._towards_camera(positions)
        else:
            self._facing.pop(key, None)
        if line is not None and _update_buffer(line.geometry, "positions", positions):
            line.visible = lines.visible
            if color is not None:
                line.material.color = color
            line.material.thickness = thickness  # (a side line's width can change)
            return
        if line is not None:
            self.scene.remove(line)
        look = STYLES[self.style_name]
        material = gfx.LineSegmentMaterial(
            thickness=thickness, color=color or look.get("contours", "#1e2833")
        )
        line = gfx.Line(gfx.Geometry(positions=positions), material)
        line.visible = lines.visible
        self.scene.add(line)
        self._contours[key] = line
