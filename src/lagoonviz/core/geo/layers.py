# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Points, lines and polygons with their attributes for QGIS, ArcGIS and other GIS,
written with the standard library and NumPy alone.

- :func:`write_geopackage`: any number of layers in one file (OGC GeoPackage 1.3);
- :func:`write_shapefile`: a layer as ``.shp``, ``.shx``, ``.dbf``, ``.prj`` and ``.cpg``,
  for software that takes nothing else: names of ten letters, one kind of geometry.

Rasters, Google Earth and GeoJSON: :mod:`lagoonviz.core.geo.write`. A layer's geometries are
arrays of (n, 2) places: one for a point (1, 2) or a line, for a polygon a list of rings per
part, the outer one first, then its holes (:class:`Layer`).
"""

from __future__ import annotations

import os
import sqlite3
import struct
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from lagoon_format.geo import epsg_code

from lagoonviz.core.geo.crs import wkt


class _beside:  # noqa: N801 (used as a statement)
    """A file written beside its place, then put there: never half a one."""

    def __init__(self, path: Path) -> None:
        self.path, self.part = path, path.with_name(path.name + ".part")

    def __enter__(self) -> Path:
        self.part.unlink(missing_ok=True)
        return self.part

    def __exit__(self, kind, *_rest) -> None:
        if kind is None:
            os.replace(self.part, self.path)
        else:
            self.part.unlink(missing_ok=True)


# ======================================================================== layers
@dataclass
class Layer:
    """Features of one kind with their attributes.

    ``kind``: "point", "line" or "polygon"; ``shapes``: per feature an array of places
    (a point: one), for a polygon a list of parts, each a list of rings (outer first,
    then holes); ``table``: attribute -> a value per feature (numbers or text)."""

    name: str
    kind: str
    shapes: list = field(default_factory=list)
    table: dict[str, list] = field(default_factory=dict)
    about: str = ""

    def rows(self):
        names = list(self.table)
        for k, shape in enumerate(self.shapes):
            yield shape, [_plain(self.table[n][k]) for n in names]


def _plain(value):
    """A value as Python has it; None for what is no number."""
    if isinstance(value, str) or value is None:
        return value
    if isinstance(value, bool | np.bool_):
        return int(value)
    if isinstance(value, int | np.integer):
        return int(value)
    value = float(value)
    return value if np.isfinite(value) else None


def _type(values: list) -> str:
    known = [v for v in (_plain(v) for v in values) if v is not None]
    if any(isinstance(v, str) for v in known):
        return "TEXT"
    return "INTEGER" if known and all(isinstance(v, int) for v in known) else "REAL"


def _places(kind: str, shape) -> np.ndarray:
    if kind == "polygon":
        return np.concatenate([np.asarray(r, np.float64) for part in shape for r in part])
    return np.asarray(shape, np.float64).reshape(-1, 2)


def _closed(ring, clockwise: bool) -> np.ndarray:
    """A ring that ends where it began, turning the way asked for."""
    ring = np.asarray(ring, np.float64).reshape(-1, 2)
    if not np.array_equal(ring[0], ring[-1]):
        ring = np.concatenate([ring, ring[:1]])
    if (signed_area(ring) < 0) != clockwise:
        ring = ring[::-1]
    return ring


def signed_area(ring) -> float:
    """The area in a ring, positive when it turns anticlockwise."""
    ring = np.asarray(ring, np.float64)
    x, y = (ring - ring[0]).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


# ======================================================================== GeoPackage
_TYPES = {"point": "POINT", "line": "LINESTRING", "polygon": "MULTIPOLYGON"}


def write_geopackage(path: str | Path, layers: list[Layer], crs: str = "") -> Path:
    """All layers in one ``.gpkg`` (a file of that name is replaced)."""
    path = Path(path)
    code = epsg_code(crs) if crs else None
    srs = -1 if code is None else code
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    with _beside(path) as part:
        base = sqlite3.connect(part)
        try:
            base.execute("PRAGMA application_id = 0x47504B47")
            base.execute("PRAGMA user_version = 10300")
            base.executescript(_SCHEMA)
            known = [
                ("Undefined cartesian SRS", -1, "NONE", -1, "undefined", "undefined cartesian"),
                ("Undefined geographic SRS", 0, "NONE", 0, "undefined", "undefined geographic"),
                ("WGS 84", 4326, "EPSG", 4326, wkt("EPSG:4326"), "longitude, latitude"),
            ]
            if code not in (None, 4326):
                known.append((f"EPSG:{code}", code, "EPSG", code, wkt(crs) or "undefined", ""))
            base.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)", known)
            for layer in layers:
                _add_layer(base, layer, srs, now)
            base.commit()
        finally:
            base.close()
    return path


def _add_layer(base, layer: Layer, srs: int, now: str) -> None:
    name, names = layer.name, list(layer.table)
    columns = "".join(f", {_quoted(n)} {_type(layer.table[n])}" for n in names)
    base.execute(
        f"CREATE TABLE {_quoted(name)} (fid INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, "
        f"geom {_TYPES[layer.kind]}{columns})"
    )
    marks = ",".join("?" * (len(names) + 1))
    into = ", ".join(["geom", *(_quoted(n) for n in names)])
    boxes = []

    def rows():
        for shape, values in layer.rows():
            places = _places(layer.kind, shape)
            box = (*places.min(axis=0), *places.max(axis=0))
            boxes.append(box)
            head = b"GP" + struct.pack("<BBi4d", 0, 0b00000011, srs, box[0], box[2], box[1], box[3])
            yield [head + _wkb(layer.kind, shape), *values]

    base.executemany(f"INSERT INTO {_quoted(name)} ({into}) VALUES ({marks})", rows())
    if boxes:
        b = np.array(boxes)
        box = [float(v) for v in (*b[:, :2].min(axis=0), *b[:, 2:].max(axis=0))]
    else:
        box = [None] * 4
    base.execute(
        "INSERT INTO gpkg_contents VALUES (?,'features',?,?,?,?,?,?,?,?)",
        (name, name, layer.about, now, *box, srs),
    )
    base.execute(
        "INSERT INTO gpkg_geometry_columns VALUES (?,'geom',?,?,0,0)",
        (name, _TYPES[layer.kind], srs),
    )


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _wkb(kind: str, shape) -> bytes:
    def ring(places) -> bytes:
        return struct.pack("<I", len(places)) + np.asarray(places, "<f8").tobytes()

    if kind == "point":
        return struct.pack("<BI", 1, 1) + np.asarray(shape, "<f8").reshape(-1)[:2].tobytes()
    if kind == "line":
        return struct.pack("<BI", 1, 2) + ring(np.asarray(shape, "<f8").reshape(-1, 2))
    out = [struct.pack("<BII", 1, 6, len(shape))]
    for part in shape:
        out.append(struct.pack("<BII", 1, 3, len(part)))
        out += [ring(_closed(r, clockwise=k > 0)) for k, r in enumerate(part)]
    return b"".join(out)


_SCHEMA = """
CREATE TABLE gpkg_spatial_ref_sys (
  srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY, organization TEXT NOT NULL,
  organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL, description TEXT);
CREATE TABLE gpkg_contents (
  table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, identifier TEXT UNIQUE,
  description TEXT DEFAULT '',
  last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER,
  CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id));
CREATE TABLE gpkg_geometry_columns (
  table_name TEXT NOT NULL, column_name TEXT NOT NULL, geometry_type_name TEXT NOT NULL,
  srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL,
  CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
  CONSTRAINT uk_gc_table_name UNIQUE (table_name),
  CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
  CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id));
"""


# ======================================================================== shapefile
_CODES = {"point": 1, "line": 3, "polygon": 5}


def write_shapefile(path: str | Path, layer: Layer, crs: str = "") -> Path:
    """A layer as a shapefile; returns the ``.shp``."""
    path = Path(path).with_suffix(".shp")
    code = _CODES[layer.kind]
    records, boxes, rows = [], [], []
    for shape, values in layer.rows():
        places = _places(layer.kind, shape)
        box = (*places.min(axis=0), *places.max(axis=0))
        if layer.kind == "point":
            content = struct.pack("<I2d", code, *places[0])
        else:
            parts = [places]
            if layer.kind == "polygon":  # outer rings clockwise, holes the other way
                parts = [_closed(r, clockwise=k == 0) for part in shape for k, r in enumerate(part)]
            starts = np.cumsum([0, *(len(p) for p in parts[:-1])])
            whole = np.concatenate(parts)
            content = struct.pack("<I4d2I", code, *box, len(parts), len(whole))
            content += np.asarray(starts, "<i4").tobytes() + whole.astype("<f8").tobytes()
        records.append(content)
        boxes.append(box)
        rows.append(values)
    b = np.array(boxes or [(0.0,) * 4])
    box = (*b[:, :2].min(axis=0), *b[:, 2:].max(axis=0))
    at, index = 50, []
    for content in records:
        index.append(struct.pack(">2i", at, len(content) // 2))
        at += 4 + len(content) // 2
    if at >= 2**30:
        raise ValueError(f"{path.name}: more than a shapefile holds")

    def head(length: int) -> bytes:
        return struct.pack(">7i", 9994, 0, 0, 0, 0, 0, length) + struct.pack(
            "<2i8d", 1000, code, *box, 0, 0, 0, 0
        )

    with _beside(path) as part, open(part, "wb") as out:
        out.write(head(at))
        for k, content in enumerate(records):
            out.write(struct.pack(">2i", k + 1, len(content) // 2) + content)
    with _beside(path.with_suffix(".shx")) as part:
        part.write_bytes(head(50 + 4 * len(records)) + b"".join(index))
    with _beside(path.with_suffix(".dbf")) as part:
        part.write_bytes(_dbf(layer, rows))
    path.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")
    text = wkt(crs, esri=True) if crs else ""
    if text:
        path.with_suffix(".prj").write_text(text, encoding="ascii", errors="replace")
    else:
        path.with_suffix(".prj").unlink(missing_ok=True)
    return path


def _dbf(layer: Layer, rows: list[list]) -> bytes:
    """The attributes of a shapefile (dBase III), at least one."""
    names = list(layer.table)
    types = [_type(layer.table[n]) for n in names]
    if not names:
        names, types, rows = ["id"], ["INTEGER"], [[k + 1] for k in range(len(rows))]
    short: list[str] = []
    for name in names:  # ten letters, each its own
        stem, k = name[:10], 1
        while stem in short:
            k += 1
            stem = f"{name[: 9 - len(str(k))]}_{k}"
        short.append(stem)
    columns = []
    for k, kind in enumerate(types):
        if kind == "TEXT":
            cells = [str(r[k] or "").encode("utf-8")[:254] for r in rows]
            cells = [c.decode("utf-8", "ignore").encode("utf-8") for c in cells]
            wide = max([1, *(len(c) for c in cells)])
            columns.append((b"C", wide, 0, [c.ljust(wide) for c in cells]))
        else:
            wide, decimals = (18, 0) if kind == "INTEGER" else (24, 15)
            form = "d" if kind == "INTEGER" else ".10g"
            cells = [
                (b"" if r[k] is None else format(r[k], form).encode()).rjust(wide) for r in rows
            ]
            columns.append((b"N", wide, decimals, cells))
    size = 1 + sum(c[1] for c in columns)
    today = datetime.now()
    out = [struct.pack("<4BIHH20x", 3, today.year - 1900, today.month, today.day, len(rows),
                       33 + 32 * len(columns), size)]  # fmt: skip
    for name, (kind, wide, decimals, _cells) in zip(short, columns, strict=True):
        letters = name.encode("ascii", "replace").ljust(11, b"\0")
        out.append(struct.pack("<11sc4x2B14x", letters, kind, wide, decimals))
    out.append(b"\r")
    for k in range(len(rows)):
        out.append(b" " + b"".join(c[3][k] for c in columns))
    out.append(b"\x1a")
    return b"".join(out)


__all__ = ["Layer", "signed_area", "write_geopackage", "write_shapefile"]
