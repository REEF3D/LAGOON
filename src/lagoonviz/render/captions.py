# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The session's captions on film frames and saved images (:mod:`lagoonviz.core.captions`):
white letters with a soft dark edge, the title upper left, the numbers along the lower
edge, the note lower right; a logo in its corner. Drawn with Pillow."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from lagoonviz.core import Session
from lagoonviz.core.captions import LOGOS, any_captions, captions, numbers_at

INK, EDGE = (255, 255, 255, 255), (0, 13, 26, 140)
#: in a picture of 1080 lines: the distance to its edges, and the sizes of the letters
MARGIN, TITLE, TEXT, NUMBER = 70, 30, 25, 50
#: the logo in such a picture: its distance to the edges, how wide it is and at most how high,
#: and how far its plate reaches past it (to the sides, up and down), how round and how light
LOGO_MARGIN, LOGO_WIDE, LOGO_HIGH = 40, 330, 200
PLATE, ROUND, PLATE_LIGHT = (16, 11), 10, 218
LOGO_FOLDER = Path(__file__).with_name("assets") / "logos"

log = logging.getLogger("lagoon.captions")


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


def logo_file(name: str) -> Path:
    """Where the picture of a logo is: one of LAGOON's own (lagoonviz.core.captions.LOGOS),
    whatever its case, or a file."""
    own = {k.lower(): k for k in LOGOS}.get(name.lower())
    return LOGO_FOLDER / f"{own.lower()}.png" if own else Path(name).expanduser()


@lru_cache(maxsize=8)
def _picture(file: str, _changed: float):
    from PIL import Image

    with Image.open(file) as picture:
        return picture.convert("RGBA")


def logo_picture(name: str):
    """The picture of a logo (Pillow, RGBA); None when it cannot be read, which is logged."""
    file = logo_file(name)
    try:
        return _picture(str(file), file.stat().st_mtime)
    except (OSError, ValueError) as error:
        log.warning("the logo %s cannot be read: %s", file, error)
        return None


def _logo_boxes(said: dict, size: tuple[int, int], width: int, height: int):
    """(the logo's box, its plate's) in pixels (x, y, right, bottom), in its corner and clear
    of the captions there. ``size``: the picture's own."""
    unit = min(height / 1080, width / 1100)
    big = min(LOGO_WIDE / size[0], LOGO_HIGH / size[1]) * unit * said["logo_size"]
    w, h = max(round(size[0] * big), 1), max(round(size[1] * big), 1)
    px, py = (round(v * unit * said["logo_size"] ** 0.5) for v in PLATE)
    if not said["logo_plate"]:
        px = py = 0
    m = LOGO_MARGIN * unit
    corner = said["logo_corner"]
    x = m if "left" in corner else width - m - w - 2 * px
    y = m if "upper" in corner else height - m - h - 2 * py
    if corner.startswith("lower"):  # over what is written along the lower edge
        letters = unit * said["size"]
        if said["numbers"]:
            y = min(y, height - 160 * letters - h - 2 * py)
        elif said["note"] and corner == "lower right":
            y = min(y, height - 110 * letters - h - 2 * py)
    x, y = round(x), round(y)
    return (x + px, y + py, x + px + w, y + py + h), (x, y, x + 2 * px + w, y + 2 * py + h)


def logo_room(said: dict | None, width: int, height: int) -> tuple[str, float] | None:
    """(the logo's corner, how far it reaches in from the edge above or below it [px]) for the
    legend (lagoonviz.core.legend.place); None without one."""
    if not said or not said.get("logo"):
        return None
    full = captions(said)
    picture = logo_picture(full["logo"])
    if picture is None:
        return None
    _, plate = _logo_boxes(full, picture.size, width, height)
    upper = "upper" in full["logo_corner"]
    return full["logo_corner"], float(plate[3] if upper else height - plate[1])


def draw_logo(layer, said: dict) -> float:
    """The logo on an RGBA picture; returns how far down it reaches in its corner [px]."""
    from PIL import Image, ImageDraw

    picture = logo_picture(said["logo"])
    if picture is None:
        return 0.0
    logo, plate = _logo_boxes(said, picture.size, *layer.size)
    if said["logo_plate"]:
        w, h = plate[2] - plate[0], plate[3] - plate[1]
        mask = Image.new("L", (4 * w, 4 * h), 0)  # (smooth at its round corners)
        around = 4 * ROUND * min(layer.size[1] / 1080, layer.size[0] / 1100)
        ImageDraw.Draw(mask).rounded_rectangle(
            (0, 0, 4 * w - 1, 4 * h - 1), around, fill=PLATE_LIGHT
        )
        mask = mask.resize((w, h), Image.LANCZOS)
        ground = Image.new("RGBA", (w, h), (255, 255, 255, 0))
        ground.putalpha(mask)
        layer.alpha_composite(ground, _inside(plate, layer.size))
    small = picture.resize((logo[2] - logo[0], logo[3] - logo[1]), Image.LANCZOS)
    layer.alpha_composite(small, _inside(logo, layer.size))
    return float(plate[3])


def _inside(box, size) -> tuple[int, int]:
    return max(box[0], 0), max(box[1], 0)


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
            some = times[
                np.unique(np.linspace(0, max(len(times) - 1, 0), 120).astype(int))[: len(times)]
            ]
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

        reach = draw_logo(layer, said) if said["logo"] else 0.0
        left, low = MARGIN * unit, height - 60 * unit
        y = 82 * unit
        if reach and said["logo_corner"] == "upper left":
            y += reach - 30 * unit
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
