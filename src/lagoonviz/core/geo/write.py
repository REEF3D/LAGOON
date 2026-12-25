# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Files that maps and GIS programs open: GeoTIFF, KMZ (Google Earth), GeoJSON.

Written here, without GDAL: what LAGOON needs of the formats is small, and rasterio is not
installed everywhere.

- :func:`geotiff`: bands of float32 with their CRS (an EPSG code), no-data value, names and
  units; deflated strips. :func:`qgis_style`: beside it, the colours LAGOON shows it in (QGIS
  takes ``<name>.qml`` by itself).
- :func:`kmz`: pictures laid on the ground of Google Earth, one or one per time, with the
  colour bar and the outline of the domain.
- :func:`geojson`: polygons in longitude and latitude (RFC 7946).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import struct
import zipfile
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from lagoon_format.geo import epsg_code

from lagoonviz.core.geo.crs import is_geographic
from lagoonviz.core.geo.plan import Grid

#: what a pixel without a value has in a GeoTIFF (ArcGIS and QGIS both leave it out)
NODATA = -9999.0
_STRIP = 64
_ASCII, _SHORT, _LONG, _DOUBLE = 2, 3, 4, 12


class MapFileError(ValueError):
    pass


def geotiff(
    path: Path,
    values: np.ndarray,
    grid: Grid,
    name: str | Sequence[str] = "",
    unit: str = "",
    facts=None,
) -> Path:
    """A raster (rows, cols), or several bands (bands, rows, cols) with a ``name`` each, with
    NaN where there is nothing. ``facts``: name -> text, kept in the file's metadata (the
    time, the vertical datum, the case). A grid whose CRS is "" (not known) gives a file
    without one."""
    code = epsg_code(grid.crs) if grid.crs else None
    if grid.crs and (code is None or not 0 < code < 32767):
        raise MapFileError(f"a GeoTIFF needs a CRS with an EPSG code, not {grid.crs[:40]}")
    data = np.where(np.isfinite(values), values, NODATA).astype("<f4")
    data = data[..., None] if data.ndim == 2 else np.moveaxis(data, 0, -1)
    rows, cols, bands = data.shape
    names = [name] if isinstance(name, str) else list(name)
    strips = [zlib.compress(data[k : k + _STRIP].tobytes(), 6) for k in range(0, rows, _STRIP)]
    geographic = code is not None and is_geographic(grid.crs)
    keys = [(1024, 2 if geographic else 1), (1025, 1), (2048 if geographic else 3072, code)]
    keys = keys if code is not None else [(1025, 1)]
    geokeys = [1, 1, 0, len(keys)]
    for key, value in keys:
        geokeys += [key, 0, 1, value]
    items = [f'<Item name="{escape(k)}">{escape(str(v))}</Item>' for k, v in (facts or {}).items()]
    for k, text in enumerate(names[:bands]):
        if text:
            items.append(f'<Item name="DESC" sample="{k}" role="description">{escape(text)}</Item>')
    for k in range(bands if unit else 0):
        items.append(f'<Item name="UNITTYPE" sample="{k}" role="unittype">{escape(unit)}</Item>')
    metadata = "<GDALMetadata>" + "".join(items) + "</GDALMetadata>"
    west, dx, _, north, _, dy = grid.transform
    tags: list[tuple[int, int, Sequence | bytes]] = [
        (256, _LONG, [cols]),
        (257, _LONG, [rows]),
        (258, _SHORT, [32] * bands),
        (259, _SHORT, [8]),  # deflate
        (262, _SHORT, [1]),
        (273, _LONG, [0] * len(strips)),
        (277, _SHORT, [bands]),
        (278, _LONG, [_STRIP]),
        (279, _LONG, [len(s) for s in strips]),
        (284, _SHORT, [1]),
        (305, _ASCII, _text("LAGOON")),
        (338, _SHORT, [0] * (bands - 1)),
        (339, _SHORT, [3] * bands),  # floating point
        (33550, _DOUBLE, [dx, -dy, 0.0]),
        (33922, _DOUBLE, [0.0, 0.0, 0.0, west, north, 0.0]),
        (34735, _SHORT, geokeys),
        (42112, _ASCII, _text(metadata)),
        (42113, _ASCII, _text(f"{NODATA:g}")),
    ]
    places, body, at = [], io.BytesIO(), 8
    for strip in strips:
        places.append(at)
        body.write(strip + b"\0" * (len(strip) % 2))
        at += len(strip) + len(strip) % 2
    if at > 0xFFFFFFF0:
        raise MapFileError("too large for a TIFF: choose larger pixels")
    tags[5] = (273, _LONG, places)
    left_out = {338} if bands == 1 else set()
    if code is None:
        left_out.add(34735)
    tags = [t for t in tags if t[0] not in left_out]
    entries, more = [], io.BytesIO()
    after = at + 2 + 12 * len(tags) + 4
    for tag, kind, value in tags:
        if isinstance(value, bytes):
            raw, count = value, len(value)
        else:
            letter = {_SHORT: "H", _LONG: "I", _DOUBLE: "d"}[kind]
            raw, count = struct.pack(f"<{len(value)}{letter}", *value), len(value)
        if len(raw) <= 4:
            field = raw.ljust(4, b"\0")
        else:
            field = struct.pack("<I", after + more.tell())
            more.write(raw + b"\0" * (len(raw) % 2))
        entries.append(struct.pack("<HHI", tag, kind, count) + field)
    path = Path(path)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<2sHI", b"II", 42, at))
        handle.write(body.getvalue())
        handle.write(struct.pack("<H", len(tags)) + b"".join(entries) + struct.pack("<I", 0))
        handle.write(more.getvalue())
    return path


def _text(text: str) -> bytes:
    return text.encode("utf-8") + b"\0"


def _hex(colour) -> str:
    return "#" + "".join(f"{round(255 * min(max(float(c), 0.0), 1.0)):02x}" for c in colour[:3])


def qgis_style(path: Path, stops: Iterable[tuple[float, Sequence[float]]], steps=False) -> Path:
    """The colours of a GeoTIFF for QGIS: ``<name>.qml`` beside it. ``stops``: (value, RGB) in
    rising order; ``steps``: each colour up to its value, else blended between them."""
    stops = list(stops)
    how = "DISCRETE" if steps else "INTERPOLATED"
    items = "\n".join(
        f'          <item alpha="255" value="{"inf" if math.isinf(v) else f"{v:.9g}"}" '
        f'label="{v:.4g}" color="{_hex(c)}"/>'
        for v, c in stops
    )
    finite = [v for v, _c in stops if math.isfinite(v)] or [0.0, 1.0]
    low, high = finite[0], finite[-1]
    text = f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.16" styleCategories="Symbology">
  <pipe>
    <rasterrenderer type="singlebandpseudocolor" band="1" opacity="1" alphaBand="-1"
        nodataColor="" classificationMin="{low:.9g}" classificationMax="{high:.9g}">
      <rasterTransparency/>
      <rastershader>
        <colorrampshader colorRampType="{how}" classificationMode="1" clip="0"
            minimumValue="{low:.9g}" maximumValue="{high:.9g}">
{items}
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
    <brightnesscontrast brightness="0" contrast="0"/>
    <huesaturation saturation="0"/>
    <rasterresampler maxOversampling="2"/>
  </pipe>
  <blendMode>0</blendMode>
</qgis>
"""
    out = Path(path).with_suffix(".qml")
    out.write_text(text, encoding="utf-8")
    return out


# ======================================================================== Google Earth
def _png(image: np.ndarray) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.asarray(image, np.uint8), "RGBA").save(out, "PNG", compress_level=6)
    return out.getvalue()


def _stamp(when: dt.datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def spans(times: Sequence[float], start: dt.datetime) -> tuple[list[tuple[str, str]], float]:
    """From when to when each output is shown on Google Earth's time slider, and how much
    faster than the run it goes: the slider knows whole seconds, so outputs closer together
    are spread out (a factor above 1)."""
    t = np.asarray(times, np.float64)
    step = float(np.diff(t).min()) if len(t) > 1 else 1.0
    slower = 1.0 if step >= 1.0 else 1.0 / max(step, 1e-9)
    at = np.round((t - (0.0 if slower == 1.0 else t[0])) * slower)
    usual = float(np.median(np.diff(at))) if len(at) > 1 else 1.0
    stops = [*at[1:], at[-1] + max(usual, 1.0)]
    whens = [
        tuple(_stamp(start + dt.timedelta(seconds=float(v))) for v in pair)
        for pair in zip(at, stops, strict=True)
    ]
    return whens, slower


def kmz(
    path: Path,
    pictures: Iterable[tuple[str, np.ndarray]],
    bounds: tuple[float, float, float, float],
    title: str,
    text: str = "",
    whens: Sequence[tuple[str, str]] | None = None,
    legend: np.ndarray | None = None,
    outline: np.ndarray | None = None,
) -> Path:
    """Pictures on the ground (``pictures``: (name, RGBA image with row 0 in the north, its
    pixels evenly spaced in longitude and latitude), taken one after the other) in ``bounds``
    (west, south, east, north, degrees). ``whens``: from, to of each; ``legend``: an RGBA image
    kept in the window's corner; ``outline``: (n, 2) longitude, latitude of the domain."""
    west, south, east, north = bounds
    middle = (0.5 * (west + east), 0.5 * (south + north))
    wide = math.hypot(
        (east - west) * 111_320.0 * math.cos(math.radians(middle[1])), (north - south) * 110_570.0
    )
    path = Path(path)
    overlays, first = [], None
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for k, (name, image) in enumerate(pictures):
            file = f"files/{k:04d}.png"
            archive.writestr(file, _png(image), zipfile.ZIP_STORED)
            span = ""
            if whens is not None:
                begin, end = whens[k]
                first = first or whens[0]
                span = f"<TimeSpan><begin>{begin}</begin><end>{end}</end></TimeSpan>"
            overlays.append(
                f"<GroundOverlay><name>{escape(name)}</name>{span}"
                f"<drawOrder>1</drawOrder><Icon><href>{file}</href></Icon>"
                f"<LatLonBox><north>{north:.10f}</north><south>{south:.10f}</south>"
                f"<east>{east:.10f}</east><west>{west:.10f}</west></LatLonBox></GroundOverlay>"
            )
        look_time = ""
        if first is not None:
            look_time = f"<gx:TimeSpan><begin>{first[0]}</begin><end>{first[1]}</end></gx:TimeSpan>"
        parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<kml xmlns="http://www.opengis.net/kml/2.2" '
            'xmlns:gx="http://www.google.com/kml/ext/2.2"><Document>',
            f"<name>{escape(title)}</name><open>1</open>",
            f"<description>{escape(text)}</description>" if text else "",
            f"<LookAt>{look_time}<longitude>{middle[0]:.8f}</longitude>"
            f"<latitude>{middle[1]:.8f}</latitude><altitude>0</altitude><heading>0</heading>"
            f"<tilt>0</tilt><range>{max(1.3 * wide, 50.0):.1f}</range></LookAt>",
        ]
        if legend is not None:
            archive.writestr("files/legend.png", _png(legend), zipfile.ZIP_STORED)
            high, broad = legend.shape[:2]
            parts.append(
                "<ScreenOverlay><name>Colours</name><Icon><href>files/legend.png</href></Icon>"
                '<overlayXY x="0" y="0" xunits="fraction" yunits="fraction"/>'
                '<screenXY x="16" y="40" xunits="pixels" yunits="pixels"/>'
                f'<size x="{broad // 2}" y="{high // 2}" xunits="pixels" yunits="pixels"/>'
                "</ScreenOverlay>"
            )
        if outline is not None and len(outline):
            line = " ".join(f"{x:.8f},{y:.8f},0" for x, y in [*outline, outline[0]])
            parts.append(
                "<Placemark><name>Domain</name><Style><LineStyle><color>ffffffff</color>"
                "<width>1.5</width></LineStyle></Style><LineString><tessellate>1</tessellate>"
                f"<coordinates>{line}</coordinates></LineString></Placemark>"
            )
        if len(overlays) > 1:
            parts.append(f"<Folder><name>Times</name>{''.join(overlays)}</Folder>")
        else:
            parts += overlays
        parts.append("</Document></kml>")
        archive.writestr("doc.kml", "\n".join(p for p in parts if p))
    return path


# ======================================================================== polygons
def geojson(path: Path, features: Iterable[tuple[list, dict]], name: str = "") -> Path:
    """``features``: (polygons, properties) with a polygon as :func:`plan.polygons` makes them
    (an outline, counter-clockwise, then its holes), in longitude and latitude."""

    def ring(points) -> list:
        closed = [[round(float(x), 8), round(float(y), 8)] for x, y in points]
        return [*closed, closed[0]]

    made = [
        {
            "type": "Feature",
            "properties": properties,
            "geometry": {
                "type": "MultiPolygon",
                "coordinates": [[ring(r) for r in polygon] for polygon in shapes],
            },
        }
        for shapes, properties in features
    ]
    path = Path(path)
    text = {"type": "FeatureCollection", "name": name or path.stem, "features": made}
    path.write_text(json.dumps(text, ensure_ascii=False, separators=(",", ":")), "utf-8")
    return path
