# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Vertical profiles read after the run, under the 3D view: the values over the height.

Each item has a plot for every place side by side, with the same axes, or all of them in one
(*In one plot*). The lines have the colours they have in the 3D view; another run is dashed,
measurements are rings, the logarithmic law is dotted with the shear velocity and the roughness
it gives. The mean over the depth is written beside the place.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from lagoonviz.core.plotting import nice_step, nice_ticks, tick_label
from lagoonviz.core.scene import VIEW_EVENTS
from lagoonviz.core.verticals import MEAN
from lagoonviz.gui.bridge import SessionBridge
from lagoonviz.gui.perf import PERF
from lagoonviz.gui.theme import COLORS, SERIES_COLORS

LEFT, RIGHT, GAP, ITEM_GAP = 56, 12, 10, 26
BOTTOM = 36
#: a plot at least [pixels]
NARROWEST = 60


class VerticalsPanel(QWidget):
    def __init__(self, bridge: SessionBridge | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("verticals")
        self.setMinimumHeight(210)  # (heights want height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.session = bridge.session if bridge else None
        self._rows: list[str] = []
        #: where the plots were drawn last: (item, numbers of the places, rectangle)
        self.boxes: list[tuple[str, list[int], QRectF]] = []
        if bridge is not None:
            bridge.timeChanged.connect(lambda _t: self.update())
            bridge.sceneChanged.connect(
                lambda event, _item: (
                    None if event in VIEW_EVENTS or event == "inputs" else self.refresh()
                )
            )
        self.refresh()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        return QSize(600, 260)

    def refresh(self) -> None:
        self._rows = []
        if self.session is not None:
            data = self.session.data
            for item_id in data.vertical_items():
                case_item = data.case_item(item_id)
                if self.session.scene.get(item_id).visible and (
                    case_item is None or case_item.visible
                ):
                    self._rows.append(item_id)
        self.update()

    @property
    def row_ids(self) -> list[str]:
        return list(self._rows)

    # ------------------------------------------------------------- painting
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        with PERF.track("verticals"):
            painter = QPainter(self)
            try:
                self._paint(painter)
            finally:
                painter.end()

    def _paint(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(COLORS["base"]))
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1.5, 8.0))
        painter.setFont(font)
        metrics = QFontMetrics(font)
        self.boxes = []
        shown = []
        for item_id in self._rows:
            curves = self.session.data.vertical_curves(item_id)
            if curves:
                together = bool(self.session.scene.get(item_id).properties.get("together"))
                shown.append((item_id, [curves] if together else [[c] for c in curves], curves))
        if not shown:
            text = "No vertical profiles. Add → Vertical profiles after the run… reads the "
            text += "velocity from the bed to the surface at the places you click."
            if self._rows:
                text = "No water at these places at this time"
            painter.setPen(QColor(COLORS["dim"]))
            painter.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, text)
            return
        plots = sum(len(boxes) for _item, boxes, _curves in shown)
        fixed = len(shown) * LEFT + (plots - len(shown)) * GAP + (len(shown) - 1) * ITEM_GAP
        width = max((self.width() - fixed - RIGHT) / plots, NARROWEST)
        line = metrics.height()
        top = 2 * line + 8
        height = max(self.height() - BOTTOM - top, 40)
        x = 0.0
        for item_id, boxes, curves in shown:
            x += LEFT
            frame = self.session.data.vertical_frame(item_id, curves)
            first = QRectF(x, top, width, height)
            for box in boxes:
                rect = QRectF(x, top, width, height)
                self.boxes.append((item_id, [c.number for c in box], rect))
                self._paint_box(painter, metrics, box, rect, frame, first=rect == first)
                x += width + GAP
            whole = QRectF(first.left(), 0, x - GAP - first.left(), 0)
            self._paint_names(painter, metrics, item_id, whole, top, height)
            x += ITEM_GAP - GAP

    def _paint_names(self, painter, metrics, item_id, whole, top, height) -> None:
        """The item's name over its plots, the value's under them, what heights are counted
        from at the left."""
        item = self.session.scene.get(item_id)
        name, unit = self.session.data.vertical_value(item_id)
        when = "mean over time" if item.properties.get("when") == MEAN else ""
        head = item.name + (f", {when}" if when else "")
        other = self.session.data.compared_with(item_id)
        head += f"  (dashed: {other})" if other else ""
        painter.setPen(QColor(COLORS["text"]))
        line = metrics.height()
        room = QRectF(whole.left() - LEFT + 8, 2, whole.width() + LEFT - 8, line + 2)
        painter.drawText(
            room,
            Qt.AlignLeft | Qt.AlignVCenter,
            metrics.elidedText(head, Qt.ElideRight, int(room.width())),
        )
        painter.setPen(QColor(COLORS["dim"]))
        under = QRectF(whole.left(), top + height + BOTTOM / 2, whole.width(), BOTTOM / 2)
        text = f"{name} [{unit}]" if unit else name
        painter.drawText(
            under,
            Qt.AlignHCenter | Qt.AlignVCenter,
            metrics.elidedText(text, Qt.ElideRight, int(whole.width())),
        )
        counted = str(item.properties.get("counted", "z"))
        painter.save()
        painter.translate(whole.left() - LEFT + 2, top + height)
        painter.rotate(-90)
        text = counted if counted.startswith("share") else f"{counted} [m]"
        text = metrics.elidedText(text, Qt.ElideRight, int(height))
        painter.drawText(QRectF(0, 0, height, line), Qt.AlignCenter, text)
        painter.restore()

    def _paint_box(self, painter, metrics, curves, rect, frame, first: bool) -> None:
        low, high, foot, top = frame
        painter.fillRect(rect, QColor(COLORS["panel"]))

        def at(value: float, height: float) -> QPointF:
            return QPointF(
                rect.left() + (value - low) / (high - low) * rect.width(),
                rect.bottom() - (height - foot) / (top - foot) * rect.height(),
            )

        line = metrics.height()
        target = max(2, int(rect.width() / 55))
        step = nice_step(high - low, target)
        for tick in nice_ticks(low, high, target):
            x = at(tick, foot).x()
            zero = abs(tick) < 1e-9 * max(abs(low), abs(high))
            painter.setPen(QPen(QColor(COLORS["dim" if zero else "border"]), 1.0))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            text = tick_label(tick, step)
            half = 0.5 * metrics.horizontalAdvance(text)
            if rect.left() - 2 <= x - half and x + half <= rect.right() + 6:
                painter.setPen(QColor(COLORS["dim"]))
                room = QRectF(x - 40, rect.bottom() + 2, 80, line)
                painter.drawText(room, Qt.AlignHCenter | Qt.AlignTop, text)
        target = max(2, int(rect.height() / (2.2 * line)))
        step = nice_step(top - foot, target)
        for tick in nice_ticks(foot, top, target):
            y = at(low, tick).y()
            painter.setPen(QPen(QColor(COLORS["border"]), 1.0))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            if first:
                painter.setPen(QColor(COLORS["dim"]))
                room = QRectF(rect.left() - 46, y - 8, 42, 16)
                painter.drawText(room, Qt.AlignRight | Qt.AlignVCenter, tick_label(tick, step))
        painter.save()
        painter.setClipRect(rect.adjusted(-1, -1, 1, 1))
        for curve in curves:
            self._paint_curve(painter, curve, at)
        painter.restore()
        self._paint_legend(painter, metrics, curves, rect)

    def _paint_curve(self, painter, curve, at) -> None:
        color = QColor(SERIES_COLORS[(curve.number - 1) % len(SERIES_COLORS)])
        if curve.low is not None:
            fine = np.isfinite(curve.low) & np.isfinite(curve.high)
            heights = curve.heights[fine]
            edge = [at(v, h) for v, h in zip(curve.low[fine], heights, strict=True)]
            edge += [at(v, h) for v, h in zip(curve.high[fine][::-1], heights[::-1], strict=True)]
            soft = QColor(color)
            soft.setAlpha(50)
            painter.setPen(Qt.NoPen)
            painter.setBrush(soft)
            painter.drawPolygon(QPolygonF(edge))
            painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(color, 1.8))
        painter.drawPath(_path(curve.heights, curve.values, at))
        if curve.other is not None:
            painter.setPen(QPen(color, 1.3, Qt.DashLine))
            painter.drawPath(_path(*curve.other, at))
        fitted = curve.fitted()
        if fitted is not None:
            painter.setPen(QPen(QColor(COLORS["text"]), 1.4, Qt.DotLine))
            painter.drawPath(_path(*fitted, at))
        if curve.measured is not None:
            painter.setPen(QPen(color, 1.4))
            for h, v in zip(*curve.measured, strict=True):
                if np.isfinite(h) and np.isfinite(v):
                    painter.drawEllipse(at(v, h), 3.0, 3.0)

    def _paint_legend(self, painter, metrics, curves, rect) -> None:
        """P1 and its mean over the depth; with the law its numbers too."""
        line = metrics.height()
        x = rect.left()
        room = rect.width() / len(curves)
        for curve in curves:
            painter.setPen(QColor(SERIES_COLORS[(curve.number - 1) % len(SERIES_COLORS)]))
            short = f"P{curve.number}"
            texts = [short + (f"  {curve.mean:.3g} mean" if np.isfinite(curve.mean) else "")]
            if curve.fit is not None:
                texts.insert(0, f"{texts[0]}  {curve.fit.text()}")
            text = next((t for t in texts if metrics.horizontalAdvance(t) < room), short)
            painter.drawText(
                QRectF(x, rect.top() - line - 2, room, line), Qt.AlignLeft | Qt.AlignVCenter, text
            )
            x += room


def _path(heights, values, at) -> QPainterPath:
    path, down = QPainterPath(), False
    for h, v in zip(heights, values, strict=True):
        if not (np.isfinite(h) and np.isfinite(v)):
            down = False
            continue
        point = at(v, h)
        if down:
            path.lineTo(point)
        else:
            path.moveTo(point)
        down = True
    return path
