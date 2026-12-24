# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The session's captions on film frames and saved images (:mod:`lagoonviz.core.captions`):
white letters with a soft dark edge, the title upper left, the numbers along the lower
edge, the note lower right. Drawn with Pillow."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from lagoonviz.core import Session
from lagoonviz.core.captions import any_captions, captions, numbers_at

INK, EDGE = (255, 255, 255, 255), (0, 13, 26, 140)
#: in a picture of 1080 lines: the distance to its edges, and the sizes of the letters
MARGIN, TITLE, TEXT, NUMBER = 70, 30, 25, 50


@lru_cache(maxsize=32)
def _font(size: int, bold: bool):
    from PIL import ImageFont

    try:
        from matplotlib import font_manager

        wanted = font_manager.FontProperties(
            family=["Inter", "Arial", "DejaVu Sans"], weight="bold" if bold else "normal"
        )
        return ImageFont.truetype(font_manager.findfont(wanted), size)
    except Exception:  # noqa: BLE001 (no matplotlib or font: Pillow's own)
        return ImageFont.load_default(size=size)


def caption_overlay(session: Session):
    """The overlay of the session's captions, or None without any."""
    return CaptionOverlay(session) if any_captions(session.scene.captions) else None


class CaptionOverlay:
    """``overlay(image, time) -> image``: the captions on an RGBA frame."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.captions = captions(session.scene.captions)
        self._room: dict = {}  # (unit) -> the width each number needs over the whole run

    def _widths(self, unit: float) -> list[float]:
        """The columns stay where they are while the numbers change."""
        if unit not in self._room:
            times = np.asarray(self.session.data.timeline()[0], float)
            if self.session.scene.play_range is not None:
                times = np.append(times, self.session.scene.play_range)
            some = times[np.unique(np.linspace(0, len(times) - 1, 120).astype(int))]
            every = [numbers_at(self.session, float(t)) for t in some] if len(times) else []
            every.append(numbers_at(self.session, self.session.scene.time))
            self._room[unit] = [
                max(self._width(number, unit) for number in column)
                for column in zip(*every, strict=True)
            ]
        return self._room[unit]

    def _width(self, number, unit: float) -> float:
        label, value, after = number
        text, big = _font(_size(TEXT, unit), False), _font(_size(NUMBER, unit), True)
        long = big.getlength(value) + (10 * unit + text.getlength(after) if after else 0)
        return max(text.getlength(label), long)

    def __call__(self, image: np.ndarray, time: float) -> np.ndarray:
        from PIL import Image, ImageDraw

        height, width = image.shape[:2]
        said = self.captions
        unit = min(height / 1080, width / 1100) * said["size"]
        picture = Image.fromarray(np.ascontiguousarray(image[..., :4], dtype=np.uint8), "RGBA")
        layer = Image.new("RGBA", picture.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(layer)
        edge = max(round(2.5 * unit), 1)

        def write(x: float, y: float, text: str, size: float, bold: bool = False, at="ls"):
            font = _font(_size(size, unit), bold)
            draw.text(
                (x, y), text, font=font, fill=INK, anchor=at, stroke_width=edge, stroke_fill=EDGE
            )
            draw.text((x, y), text, font=font, fill=INK, anchor=at)
            return font.getlength(text)

        left, low = MARGIN * unit, height - 60 * unit
        y = 82 * unit
        if said["title"]:
            write(left, y, said["title"], TITLE, True)
            y += 36 * unit
        if said["subtitle"]:
            write(left, y, said["subtitle"], TEXT)
        right = width - left
        if said["note"]:
            write(right, low, said["note"], TEXT, at="rs")
            right -= _font(_size(TEXT, unit), False).getlength(said["note"]) + 40 * unit
        if said["numbers"]:
            rooms = self._widths(unit)
            gap = min(60 * unit, max((right - left - sum(rooms)) / max(len(rooms) - 1, 1), 0))
            x = left
            for (label, value, after), room in zip(
                numbers_at(self.session, time), rooms, strict=True
            ):
                write(x, low - 52 * unit, label, TEXT)
                w = write(x, low, value, NUMBER, True)
                if after:
                    write(x + w + 10 * unit, low, after, TEXT)
                x += room + gap
        return np.asarray(Image.alpha_composite(picture, layer), dtype=np.uint8).copy()


def _size(size: float, unit: float) -> int:
    return max(int(round(size * unit)), 6)
