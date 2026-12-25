# SPDX-License-Identifier: GPL-3.0-or-later
"""Free surface lines (WSFLINE, WSFLINE_Y) at the current time, under the 3D view.

One row per profile item: the computed elevation along x for each of its lines,
with the wave theory dashed where FNPF wrote it. The value axis is fixed from a
spread of times, so the waves move through a steady frame while playing. Lines
have the colours they have in the 3D view.

A section drawn after the run shows what is chosen of it (*Show*): the surface, the
water over its bed, the depth, the velocity along it. *Plot: over time* draws a line at
all times in one picture, place against time: waves are slanted stripes, a reflected
wave slants the other way. A click there goes to that time.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from lagoonviz.core import colormaps
from lagoonviz.core.plotting import nice_step, nice_ticks, tick_label
from lagoonviz.core.scene import VIEW_EVENTS
from lagoonviz.gui.bridge import SessionBridge
from lagoonviz.gui.perf import PERF
from lagoonviz.gui.theme import COLORS, SERIES_COLORS

LEFT = 64
RIGHT = 14
TOP = 22
BOTTOM = 24
ROW_GAP = 8
#: the colour bar beside a picture over time, with its numbers
BAR = 74
#: what a line of a section shows about zero: coloured blue to red
ABOUT_ZERO = ("eta", "along", "across")


class ProfilesPanel(QWidget):
    def __init__(self, bridge: SessionBridge | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("profiles")
        self.setMinimumHeight(90)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.session = bridge.session if bridge else None
        self._rows: list[str] = []
        self._ranges: dict[tuple, tuple[float, float]] = {}
        #: the pictures over time, by what they show, and where they were drawn last
        self._tables: dict[tuple, tuple] = {}
        self._pictures: dict[tuple, QImage] = {}
        self._over_time: dict[str, tuple[QRectF, float, float]] = {}
        self._drag = ""
        if bridge is not None:
            bridge.timeChanged.connect(lambda _t: self.update())
            bridge.sceneChanged.connect(
                lambda event, _item: (
                    None if event in VIEW_EVENTS or event == "inputs" else self.refresh()
                )
            )
        self.refresh()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        return QSize(600, 180)

    # ------------------------------------------------------------- data
    def refresh(self) -> None:
        self._rows = []
        if self.session is not None:
            data = self.session.data
            for item_id in data.profile_items():
                item = self.session.scene.get(item_id)
                case_item = data.case_item(item_id)
                if item.visible and (case_item is None or case_item.visible):
                    self._rows.append(item_id)
        self.update()

    @property
    def row_ids(self) -> list[str]:
        return list(self._rows)

    def _value_range(self, item_id: str, numbers: list[int]) -> tuple[float, float]:
        """Elevation range of the shown lines over the run (kept once found)."""
        data = self.session.data
        found = data.profile_set(item_id)
        theory = bool(self.session.scene.get(item_id).properties.get("theory", True))
        against = self.session.scene.get(item_id).properties.get("against", "")
        key = (item_id, id(found), tuple(numbers), theory, self._shown(item_id), against)
        if key not in self._ranges:
            lows, highs = [], []
            if hasattr(found, "file"):  # a section: all of it is there
                shown = self._shown(item_id)
                every = [found.values[shown]]
                if shown == "z" and "bed" in found.values:
                    every.append(found.values["bed"])
                other = data._other_section(str(against))[1]
                if other is not None and shown in other.values:
                    every.append(other.values[shown])
                every = [v for v in every if np.isfinite(v).any()]
                lows = [float(np.nanmin(v)) for v in every]
                highs = [float(np.nanmax(v)) for v in every]
                numbers = []
            for number in numbers:
                try:
                    low, high = found.value_range(number) if found else (0.0, 1.0)
                except (OSError, ValueError):  # not read (yet): nothing is kept
                    return 0.0, 1.0
                lows.append(low)
                highs.append(high)
            low, high = (min(lows), max(highs)) if lows else (0.0, 1.0)
            pad = 0.06 * (high - low) or 0.5
            self._ranges[key] = (low - pad, high + pad)
        return self._ranges[key]

    def _shown(self, item_id: str) -> str:
        """What of a section an item shows ("eta" of REEF3D's lines)."""
        found = self.session.data.profile_set(item_id)
        if not hasattr(found, "file"):
            return "eta"
        chosen = str(self.session.scene.get(item_id).properties.get("shows", ""))
        return chosen if chosen in found.values else found.usual()

    def is_over_time(self, item_id: str) -> bool:
        return self.session.scene.get(item_id).properties.get("plot") == "over time"

    def _table(self, item_id: str, number: int) -> tuple:
        """(places, times, values, low, high) of a line over the run (kept)."""
        found = self.session.data.profile_set(item_id)
        shown = self._shown(item_id)
        key = (item_id, id(found), len(found.times), shown, number)
        if key not in self._tables:
            for old in [k for k in self._tables if k[0] == item_id]:
                del self._tables[old]
            x, times, values = found.table(shown, number)
            values = np.asarray(values, np.float64)
            fine = values[np.isfinite(values)]
            low, high = np.percentile(fine, [0.5, 99.5]) if fine.size else (0.0, 1.0)
            if shown in ABOUT_ZERO and low < 0 < high:
                high = max(high, -low)
                low = -high
            if high <= low:
                high = low + 1.0
            self._tables[key] = (x, times, values, float(low), float(high), key)
        return self._tables[key]

    def _picture(self, item_id: str, number: int, width: int, height: int, x_low, x_high):
        """The picture over time, ``width`` x ``height`` pixels: places from ``x_low`` to
        ``x_high``, the first time at the bottom."""
        x, times, values, low, high, key = self._table(item_id, number)
        key = (*key, width, height, x_low, x_high)
        if key not in self._pictures:
            self._pictures = {k: v for k, v in self._pictures.items() if k[0] != item_id}
            columns = np.linspace(x_low, x_high, width)
            order = np.argsort(x)
            rows = np.linspace(times[-1], times[0], height)
            at = np.interp(rows, times, np.arange(len(times)))
            first = np.minimum(at.astype(int), max(len(times) - 2, 0))
            share = (at - first)[:, None]
            across = np.stack(
                [np.interp(columns, x[order], v[order], np.nan, np.nan) for v in values]
            )
            second = np.minimum(first + 1, len(times) - 1)
            field = across[first] * (1 - share) + across[second] * share
            name = "balance" if low < 0 < high and low == -high else "viridis"
            rgb = colormaps.lut(name, 256)[:, :3]
            level = np.nan_to_num((field - low) / (high - low), nan=0.0)
            colours = rgb[(np.clip(level, 0, 1) * 255).round().astype(int)]
            if colours.dtype.kind == "f":
                colours = (np.clip(colours, 0, 1) * 255).round().astype(np.uint8)
            alpha = np.where(np.isfinite(field), 255, 0).astype(np.uint8)
            pixels = np.dstack([colours.astype(np.uint8), alpha]).copy()
            image = QImage(pixels.data, width, height, 4 * width, QImage.Format_RGBA8888)
            self._pictures[key] = image.copy()
        return self._pictures[key]

    # ------------------------------------------------------------- mouse
    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self._drag = ""
        if event.button() == Qt.LeftButton:
            for item_id, (rect, _first, _last) in self._over_time.items():
                if rect.contains(event.position()):
                    self._drag = item_id
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._drag not in self._over_time or not self.session.data.time_in_seconds():
            return
        rect, first, last = self._over_time[self._drag]
        share = (rect.bottom() - event.position().y()) / max(rect.height(), 1.0)
        self.session.set_time(first + min(max(share, 0.0), 1.0) * (last - first))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self._drag = ""

    # ------------------------------------------------------------- painting
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        with PERF.track("profiles"):
            self._paint()

    def _paint(self) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(COLORS["base"]))
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1.5, 8.0))
        painter.setFont(font)
        metrics = QFontMetrics(font)
        data = self.session.data if self.session is not None else None
        rows = []
        if data is not None:
            for item_id in self._rows:
                lines = data.profile_lines(item_id)
                if lines:
                    rows.append((item_id, lines))
        if not rows:
            painter.setPen(QColor(COLORS["dim"]))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter | Qt.TextWordWrap,
                "No free surface lines. Open a case with WSFLINE output, "
                "or add one with Add → Free surface line.",
            )
            painter.end()
            return
        self._tables = {k: v for k, v in self._tables.items() if k[0] in self._rows}
        lows = [float(np.nanmin(line.x)) for _, lines in rows for line in lines if line.x.size]
        highs = [float(np.nanmax(line.x)) for _, lines in rows for line in lines if line.x.size]
        x_low, x_high = (min(lows), max(highs)) if lows else (0.0, 1.0)
        if x_high <= x_low:
            x_high = x_low + 1.0
        self._over_time = {}
        pictures = any(self.is_over_time(item_id) for item_id, _ in rows)
        width = max(self.width() - LEFT - (BAR if pictures else RIGHT), 10)

        def x_of(x: float) -> float:
            return LEFT + (x - x_low) / (x_high - x_low) * width

        target = max(2, int(self.width() / 110))
        x_ticks = nice_ticks(x_low, x_high, target)
        x_step = nice_step(x_high - x_low, target)
        n = len(rows)
        height = max((self.height() - BOTTOM - (n - 1) * ROW_GAP) / n, 20.0)
        rect = None
        for i, (item_id, lines) in enumerate(rows):
            top = i * (height + ROW_GAP) + TOP
            rect = QRectF(LEFT, top, width, height - TOP)
            if self.is_over_time(item_id):
                self._paint_over_time(painter, metrics, item_id, lines[0], rect, (x_low, x_high))
            else:
                self._paint_row(painter, metrics, item_id, lines, rect, x_of, x_ticks)
        painter.setPen(QColor(COLORS["dim"]))
        along = sorted({line.axis for _, lines in rows for line in lines}) or ["x"]
        where = self.session.data.common_origin()
        names = ["along it" if a == "s" else where.axis_name(a)[: -len(" [m]")] for a in along]
        text = ", ".join(names) + " [m]"
        wide = metrics.horizontalAdvance(text) + 6
        box = QRectF(self.width() - RIGHT - wide, rect.bottom() + 3, wide, BOTTOM - 4)
        for tick in x_ticks:
            half = 0.5 * metrics.horizontalAdvance(tick_label(tick, x_step))
            if x_of(tick) + half > box.left():
                continue  # (the axis' name is there)
            painter.drawText(
                QRectF(x_of(tick) - 40, rect.bottom() + 3, 80, BOTTOM - 4),
                Qt.AlignHCenter | Qt.AlignTop,
                tick_label(tick, x_step),
            )
        painter.drawText(box, Qt.AlignRight | Qt.AlignTop, text)
        painter.end()

    def _paint_over_time(self, painter, metrics, item_id, line, rect, places) -> None:
        """A line at all times: place against time, the current time marked."""
        from lagoonviz.core.sampling import SHOWN

        item = self.session.scene.get(item_id)
        _x, times, _values, low, high, _key = self._table(item_id, line.number)
        painter.fillRect(rect, QColor(COLORS["panel"]))
        title, unit = SHOWN.get(self._shown(item_id), (self._shown(item_id), ""))
        if len(times) > 1:
            ratio = self.devicePixelRatioF()
            size = max(int(rect.width() * ratio), 2), max(int(rect.height() * ratio), 2)
            painter.drawImage(rect, self._picture(item_id, line.number, *size, *places))
            first, last = float(times[0]), float(times[-1])
            self._over_time[item_id] = (QRectF(rect), first, last)

            def y_of(t: float) -> float:
                return rect.bottom() - (t - first) / (last - first) * rect.height()

            target = max(2, int(rect.height() / (1.8 * metrics.height())))
            step = nice_step(last - first, target)
            painter.setPen(QColor(COLORS["dim"]))
            for tick in nice_ticks(first, last, target):
                painter.drawText(
                    QRectF(0, y_of(tick) - 8, LEFT - 6, 16),
                    Qt.AlignRight | Qt.AlignVCenter,
                    tick_label(tick, step) + " s",
                )
            now = self.session.scene.time
            if self.session.data.time_in_seconds() and first <= now <= last:
                painter.setPen(QPen(QColor(COLORS["cursor"]), 1.6))
                painter.drawLine(QPointF(rect.left(), y_of(now)), QPointF(rect.right(), y_of(now)))
            self._paint_bar(painter, metrics, rect, low, high)
        head = f"{item.name} · {title}" + (f" [{unit}]" if unit else "") + " over time"
        painter.setPen(QColor(COLORS["text"]))
        painter.drawText(
            QRectF(rect.left() + 2, rect.top() - TOP + 2, rect.width(), TOP - 4),
            Qt.AlignVCenter,
            head,
        )

    @staticmethod
    def _paint_bar(painter, metrics, rect, low: float, high: float) -> None:
        name = "balance" if low < 0 and low == -high else "viridis"
        colours = colormaps.lut(name, 64)[::-1, :3]
        if colours.dtype.kind == "f":
            colours = np.clip(colours, 0, 1) * 255
        pixels = np.dstack([colours.round().astype(np.uint8)[:, None, :], np.full((64, 1), 255)])
        pixels = pixels.astype(np.uint8).copy()
        image = QImage(pixels.data, 1, 64, 4, QImage.Format_RGBA8888).copy()
        bar = QRectF(rect.right() + 8, rect.top(), 9, rect.height())
        painter.drawImage(bar, image)
        painter.setPen(QColor(COLORS["dim"]))
        target = max(2, int(rect.height() / (2.2 * metrics.height())))
        step = nice_step(high - low, target)
        for tick in nice_ticks(low, high, target):
            y = rect.bottom() - (tick - low) / (high - low) * rect.height()
            painter.drawText(
                QRectF(bar.right() + 4, y - 8, BAR - 22, 16),
                Qt.AlignLeft | Qt.AlignVCenter,
                tick_label(tick, step),
            )

    def _paint_row(self, painter, metrics, item_id, lines, rect, x_of, x_ticks) -> None:
        data = self.session.data
        item = self.session.scene.get(item_id)
        theory = bool(item.properties.get("theory", True))
        painter.fillRect(rect, QColor(COLORS["panel"]))
        low, high = self._value_range(item_id, [line.number for line in lines])
        target = max(2, int(rect.height() / (1.8 * metrics.height())))
        ticks = nice_ticks(low, high, target)
        step = nice_step(high - low, target)

        def y_of(value: float) -> float:
            return rect.bottom() - (value - low) / (high - low) * rect.height()

        grid = QColor(COLORS["border"])
        painter.setPen(QPen(grid, 1))
        for tick in x_ticks:
            painter.drawLine(QPointF(x_of(tick), rect.top()), QPointF(x_of(tick), rect.bottom()))
        last = math.inf
        for tick in ticks:
            y = y_of(tick)
            painter.setPen(QPen(grid, 1))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            if abs(last - y) < metrics.height():
                continue
            last = y
            painter.setPen(QColor(COLORS["dim"]))
            painter.drawText(
                QRectF(0, y - 8, LEFT - 6, 16),
                Qt.AlignRight | Qt.AlignVCenter,
                tick_label(tick, step),
            )

        painter.save()
        painter.setClipRect(rect.adjusted(0, -1, 0, 1))
        found = data.profile_set(item_id)
        section, shown = hasattr(found, "file"), self._shown(item_id)
        if section and item.properties.get("band"):
            every = found.values[shown]
            with np.errstate(all="ignore"):
                least = np.fmin.reduce(every, axis=0).astype(np.float64)
                most = np.fmax.reduce(every, axis=0).astype(np.float64)
            shade = QColor(SERIES_COLORS[0])
            shade.setAlphaF(0.22)
            _fill(painter, found.x, least, most, x_of, y_of, shade)
        for index, line in enumerate(lines):
            color = QColor(SERIES_COLORS[index % len(SERIES_COLORS)])
            if line.under is not None:  # the water over its bed
                shade = QColor(color)
                shade.setAlphaF(0.25)
                _fill(painter, line.x, line.under, line.eta, x_of, y_of, shade)
                painter.setPen(QPen(QColor(BED), 1.8))
                painter.drawPath(_path(line.x, line.under, x_of, y_of))
            painter.setPen(QPen(color, 1.6))
            painter.drawPath(_path(line.x, line.eta, x_of, y_of))
            if theory and line.theory is not None:
                pen = QPen(color, 1.2, Qt.DashLine)
                painter.setPen(pen)
                painter.drawPath(_path(line.x, line.theory, x_of, y_of))
        painter.restore()

        # title and legend
        profile = data.profile(item_id)
        x = rect.left() + 2
        title = item.name + (f" · t = {profile.time:.2f} s" if profile is not None else "")
        painter.setPen(QColor(COLORS["text"]))
        painter.drawText(QRectF(x, rect.top() - TOP + 2, 400, TOP - 4), Qt.AlignVCenter, title)
        x += metrics.horizontalAdvance(title) + 14
        for index, line in enumerate(lines):
            color = QColor(SERIES_COLORS[index % len(SERIES_COLORS)])
            text = f"line {line.number} ({line.across} = {line.y:g})"
            if section:
                from lagoonviz.core.sampling import SHOWN

                name, unit = SHOWN.get(shown, (shown, ""))
                text = name + (f" [{unit}]" if unit else "")
                if line.axis != "s":
                    off = data.origin(item_id).shift["xy".index(line.across)]
                    text += f" at {line.across} = {line.y + off:.10g}"
            painter.fillRect(QRectF(x, rect.top() - TOP / 2 - 1, 10, 3), color)
            painter.setPen(QColor(COLORS["text"]))
            painter.drawText(
                QRectF(x + 14, rect.top() - TOP + 2, 400, TOP - 4), Qt.AlignVCenter, text
            )
            x += 14 + metrics.horizontalAdvance(text) + 14
        if theory and any(line.theory is not None for line in lines):
            painter.setPen(QColor(COLORS["dim"]))
            painter.drawText(
                QRectF(x, rect.top() - TOP + 2, 400, TOP - 4),
                Qt.AlignVCenter,
                f"dashed: {data.compared_with(item_id) or 'wave theory'}",
            )


#: the bed's line
BED = "#a08a62"


def _fill(painter, x, low, high, x_of, y_of, colour) -> None:
    """The area between two lines, broken where either is not there."""
    ok = np.isfinite(low) & np.isfinite(high)
    ends = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    for start, end in zip(ends[::2], ends[1::2], strict=True):
        if end - start < 2:
            continue
        path = QPainterPath()
        path.moveTo(x_of(float(x[start])), y_of(float(high[start])))
        for k in range(start + 1, end):
            path.lineTo(x_of(float(x[k])), y_of(float(high[k])))
        for k in range(end - 1, start - 1, -1):
            path.lineTo(x_of(float(x[k])), y_of(float(low[k])))
        path.closeSubpath()
        painter.fillPath(path, colour)


def _path(x: np.ndarray, values: np.ndarray, x_of, y_of) -> QPainterPath:
    path = QPainterPath()
    drawing = False
    for xi, vi in zip(x, values, strict=False):
        if not (math.isfinite(xi) and math.isfinite(vi)):
            drawing = False
            continue
        point = QPointF(x_of(float(xi)), y_of(float(vi)))
        if drawing:
            path.lineTo(point)
        else:
            path.moveTo(point)
            drawing = True
    return path
