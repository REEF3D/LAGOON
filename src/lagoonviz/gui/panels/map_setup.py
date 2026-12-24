# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Map tab of the set-up: where a case lies on the Earth, its domain on the map,
and its bathymetry.

- *Find the place*: a place name (Kartverket, OpenStreetMap; "name, municipality"
  narrows it) or latitude, longitude;
  the domain's centre goes there (in the place's UTM zone when the case has no CRS
  yet), with a background map. A case started on the map (File → New case from
  map) is a draft until *Create case…* puts it in a folder of its own.
- *Georeference*: the CRS (EPSG code, or WKT with pyproj), the model's origin in it,
  its rotation and vertical datum; *Apply* writes ``georef.json``.
- *Domain*: *Draw on the map* — drag the domain's rectangle in the 2D top view
  (B 10), Shift + drag turns the model on the map about the domain's centre; or type
  the extent and the rotation.
- *Background map*: a map or satellite image round the domain (a "Background map"
  item, in the set-up and over the results).
- *Bathymetry*: downloaded for the domain (Kartverket's land and sea model in
  Norway, EMODnet in European seas), or a GeoTIFF, ASCII grid or x y z file of
  yours, carried onto a grid over the domain and written as geo.dat in model
  coordinates (G 10 1). A download's bed next to the coast (*Near the coast*: a
  beach profile, the smoothest bed, or 1 m as before), files of one's own laid over
  it and ICESat-2's nearshore soundings. *Run DIVEMesh*
  then makes the grid.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from PySide6.QtCore import QLocale, QObject, Qt, Signal
from PySide6.QtGui import QColor, QDoubleValidator, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.geo.bathy import Cancelled
from lagoonviz.core.geo.crs import (
    COMMON,
    CrsError,
    describe,
    is_known,
)
from lagoonviz.core.geo.places import Place, search
from lagoonviz.core.kinds import BASEMAP_SOURCES
from lagoonviz.gui.jobs import hold
from lagoonviz.gui.panels.setup_actions import EXPECTED, run_action
from lagoonviz.gui.theme import COLORS

log = logging.getLogger(__name__)

#: where geo.dat comes from: downloaded for the domain, or a file
BATHYMETRY_CHOICES = {
    "Download: best available": "best",
    "Download: Kartverket, land and sea (Norway)": "kartverket",
    "Download: EMODnet (European seas)": "emodnet",
    "Download: Copernicus DEM 30 m (land, world)": "copernicus",
    "Download: NOAA ETOPO 2022 (land and sea, world)": "etopo",
    "Download: GEBCO 2020 (land and sea, world)": "gebco",
    "A file of mine…": "file",
}
#: where the Map tab starts when no case is open: Trondheim, its harbour and Nidelva
DEFAULT_PLACE = Place("Trondheim", 63.4365, 10.3980, "town", "Trøndelag", "default")
#: a search with no case placed yet prefers the places near this one
_DEFAULT_NEAR = (DEFAULT_PLACE.lat, DEFAULT_PLACE.lon)
METHODS = {"Linear (TIN)": "tin", "Inverse distance": "idw", "Nearest point": "nearest"}
#: a download's bed next to the coast (lagoonviz.core.geo.nearshore)
NEARSHORE_CHOICES = {
    "A beach profile (Dean)": "dean",
    "The smoothest bed (creeks, mudflats)": "smooth",
    "At most 1 m deep (as before)": "flat",
}
#: geo.dat's resolution: DIVEMesh's cell size, the finest the data has, or a spacing
RESOLUTIONS = {
    "As DIVEMesh's cells (B 1)": None,
    "The finest the data has": "finest",
    "Every … m": "every",
}


class _Runner(QObject):
    """Carries a worker thread's progress and end to the window's thread."""

    progressed = Signal(int, str)
    done = Signal(object)


class NumberField(QLineEdit):
    """A number typed as text (metres, degrees): narrow, any size of number, the unit
    after it. ``valueChanged`` when edited and confirmed; an empty field is 0 (or its
    placeholder's meaning)."""

    valueChanged = Signal(float)

    def __init__(self, low: float, high: float, decimals: int = 3, unit: str = "") -> None:
        super().__init__()
        self.low, self.high, self.decimals = float(low), float(high), int(decimals)
        validator = QDoubleValidator(self.low, self.high, self.decimals, self)
        validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        validator.setLocale(QLocale.c())  # a point as the decimal mark, as in the files
        self.setValidator(validator)
        self.setMinimumWidth(60)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if unit:
            self.setToolTip(unit.strip())
            self.addAction(_unit_icon(unit), QLineEdit.ActionPosition.TrailingPosition)
        self.editingFinished.connect(lambda: self.valueChanged.emit(self.value()))

    def value(self) -> float:
        try:
            number = float(self.text().strip() or 0.0)
        except ValueError:
            return 0.0
        if number != number:  # nan: no value
            return 0.0
        return min(max(number, self.low), self.high)

    def setValue(self, value: float) -> None:  # noqa: N802 (as QDoubleSpinBox)
        text = f"{float(value):.{self.decimals}f}".rstrip("0").rstrip(".")
        self.setText("0" if text in ("", "-0") else text)
        if not self.signalsBlocked():
            self.valueChanged.emit(self.value())


def _unit_icon(unit: str):
    """The unit (m, °) drawn small at the end of a field."""
    from PySide6.QtGui import QIcon, QPainter, QPixmap

    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setPen(QColor(COLORS["dim"]))
    font = painter.font()
    font.setPixelSize(20)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignCenter, unit.strip())
    painter.end()
    return QIcon(pixmap)


def _rotation_slider(tip: str) -> QSlider:
    """A slider over -180° … 180° in tenths of a degree."""
    slider = QSlider(Qt.Horizontal)
    slider.setRange(-1800, 1800)
    slider.setSingleStep(10)  # the arrow keys: 1°
    slider.setPageStep(150)  # page up and down: 15°
    slider.setToolTip(tip)
    return slider


def _wrapped(degrees: float) -> float:
    """An angle in (-180°, 180°]."""
    turned = (float(degrees) + 180.0) % 360.0 - 180.0
    return 180.0 if turned == -180.0 else turned


def _combo() -> QComboBox:
    """A combo box that narrows with the panel (long entries are elided)."""
    box = QComboBox()
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(10)
    box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return box


def _spin(low: float, high: float, decimals: int = 3, suffix: str = "") -> NumberField:
    return NumberField(low, high, decimals, suffix)


class OverlayDialog(QDialog):
    """How a file of one's own is read: its CRS, depths or heights, and how far its
    zero (a chart's datum) lies below mean sea level."""

    def __init__(self, name: str, parent=None, path: str | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Over the download: {name}")
        self.path = path
        form = QFormLayout(self)
        self.crs = QLineEdit()
        self.crs.setPlaceholderText("the file's own, else the case's")
        self.crs.setToolTip("EPSG:4326 for longitude, latitude; 'model' for model coordinates")
        self.depths = QCheckBox("The file gives depths (positive down)")
        self.below_msl = _spin(0.0, 20.0, 2, " m")
        self.below_msl.setPlaceholderText("0: on mean sea level")
        self.below_msl.setToolTip(
            "How far the file's zero lies below mean sea level: a chart's datum (lowest "
            "astronomical tide, about half the spring tidal range), from the chart's "
            "datum notes or tide tables"
        )
        self.columns = QLineEdit()
        self.columns.setPlaceholderText("found from the header, else the first three")
        self.columns.setToolTip(
            "Which columns are x, y and z: their names in the header (e.g. Longitude, "
            "Latitude, Average depth) or their numbers from 1"
        )
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        self.columns.editingFinished.connect(self._preview)
        form.addRow("Its CRS", self.crs)
        form.addRow(self.depths)
        form.addRow("Its zero below MSL", self.below_msl)
        form.addRow("Columns", self.columns)
        form.addRow(self.preview)
        self._preview(first=True)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def chosen_columns(self) -> list | None:
        text = self.columns.text().strip()
        if not text:
            return None
        words = [w.strip() for w in text.split(",") if w.strip()]
        return [int(w) - 1 if w.isdigit() else w for w in words]

    def _preview(self, first: bool = False) -> None:
        """What the file's columns are and the z of its first points."""
        from lagoonviz.core.geo.raster import (
            POINT_SUFFIXES,
            RasterError,
            header,
            pick_columns,
            read_points,
        )

        if not self.path or Path(self.path).suffix.lower() not in POINT_SUFFIXES:
            self.preview.setText("")
            return
        names = header(self.path)
        try:
            picked = pick_columns(names, self.chosen_columns())
            points = read_points(self.path, limit=2000, columns=self.chosen_columns())
        except (RasterError, ValueError, OSError) as error:
            self.preview.setText(f"Cannot read it so: {error}")
            return
        label = [names[k] if k < len(names) else f"column {k + 1}" for k in picked]
        z = points[:, 2]
        self.preview.setText(
            f"x, y, z: {', '.join(label)}; z of the first {len(z):,} points from "
            f"{z.min():g} to {z.max():g}"
        )
        if first and any("depth" in n.lower() for n in label[2:]):
            self.depths.setChecked(z.mean() > 0)  # depths, positive down

    def spec(self, path: str) -> dict:
        spec = {
            "path": path,
            "crs": self.crs.text().strip() or None,
            "depths": self.depths.isChecked(),
            "below_msl": self.below_msl.value(),
        }
        if self.chosen_columns():
            spec["columns"] = self.chosen_columns()
        return spec


def describe_overlay(spec: dict) -> str:
    """A file of one's own in the list, in a few words."""
    from lagoonviz.core.geo import icesat2

    path = Path(spec["path"])
    if icesat2.is_atl24(path):
        return f"{path.name}  ·  ICESat-2, near the coast"
    words = [path.name]
    if spec.get("crs"):
        words.append(str(spec["crs"]))
    if spec.get("depths"):
        words.append("depths")
    if spec.get("below_msl"):
        words.append(f"zero {float(spec['below_msl']):g} m below MSL")
    if spec.get("columns"):
        words.append("columns " + ", ".join(str(c) for c in spec["columns"]))
    return "  ·  ".join(words)


class MapTab(QWidget):
    """The Map tab of the set-up panel (module doc)."""

    #: the user wants to draw the domain in the 2D view (the main window starts it)
    drawDomain = Signal(str)
    #: turn the 3D view so north points up the screen
    northUp = Signal()
    #: a message for the panel's status line: (text, error)
    message = Signal(str, bool)
    #: the user wants to start a case on the map (the main window asks where)
    newCase = Signal()

    def __init__(self, panel, parent=None) -> None:
        super().__init__(parent)
        self.panel = panel
        self.session = panel.session
        self._bathymetry: Path | None = None
        self._shown_georef: tuple | None = None
        self._shown_domain: tuple | None = None

        # ---- georeference
        self.crs = _combo()
        self.crs.setEditable(True)
        self.crs.setInsertPolicy(QComboBox.NoInsert)
        for code, name in COMMON.items():
            self.crs.addItem(f"EPSG:{code}  ·  {name}", f"EPSG:{code}")
        self.crs.setToolTip(
            "The coordinate reference system: an EPSG code (EPSG:25833 = ETRS89 / UTM 33N), "
            "or WKT with pyproj installed"
        )
        self.crs.setCurrentIndex(-1)  # none until the case has one, or one is chosen
        self.crs.lineEdit().setPlaceholderText("EPSG:25833")
        self.crs.currentTextChanged.connect(self._describe_crs)
        self.crs_name = QLabel()
        self.crs_name.setWordWrap(True)
        self.x0 = _spin(-1e9, 1e9, 3, " m")
        self.y0 = _spin(-1e9, 1e9, 3, " m")
        self.rotation = _spin(-360.0, 360.0, 3, " °")
        self.rotation.setToolTip("Counter-clockwise from east to the model's x-axis")
        self.rotation.valueChanged.connect(self._describe_bearing)
        #: the middle of the view (model x, y) or None: set by the window
        self.view_centre = None
        #: the point a rotation slider turns about while it is dragged
        self._pivot = None
        self.rotation_slider = _rotation_slider(
            "Drag to turn the georeference about the middle of the view and see it on the "
            "map as you go; it is written when let go"
        )
        self.rotation_slider.valueChanged.connect(
            lambda v: self._slid(self.rotation_slider, v, about_origin=True)
        )
        self.rotation_slider.sliderReleased.connect(
            lambda: self._slid(self.rotation_slider, self.rotation_slider.value(), True, True)
        )
        self.north_button = QPushButton("North up")
        self.north_button.setToolTip("Turn the 3D view so north points up the screen (N)")
        self.north_button.clicked.connect(lambda _checked=False: self.northUp.emit())
        self.bearing = QLabel()
        self.datum = QLineEdit()
        self.datum.setPlaceholderText("EPSG:5941 (NN2000), LAT, MSL …")
        self.z_offset = _spin(-1e5, 1e5, 3, " m")
        self.z_offset.setToolTip("The height of the model's z = 0 in the vertical datum")
        self.apply_button = QPushButton("Apply")
        self.apply_button.setToolTip("Write georef.json in the case folder")
        self.apply_button.clicked.connect(self.apply)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Take georef.json away")
        self.remove_button.clicked.connect(self.remove)
        self.place = QLineEdit()
        self.place.setPlaceholderText(
            "Nidelva · Nidelva, Arendal (name, municipality) · 63.44, 10.40"
        )
        self.place.setToolTip(
            "A place name (Kartverket in Norway, OpenStreetMap elsewhere) or latitude, "
            "longitude: the centre of the domain goes there (in its UTM zone when the case "
            "has no CRS yet)"
        )
        self.place.returnPressed.connect(self.place_domain)
        self.place_button = QPushButton("Find")
        self.place_button.clicked.connect(self.place_domain)
        self.results = _combo()
        self.results.setToolTip("The places found: choose one to put the domain there")
        self.results.activated.connect(self._result_chosen)
        self.results.hide()
        # a case started on the map lives in the drafts folder until it gets its own
        self.draft = QLabel()
        self.draft.setWordWrap(True)
        self.create_button = QPushButton("Create case…")
        self.create_button.setToolTip(
            "Put the case in a folder of its own: input files, georef.json, geo.dat and "
            "DIVEMesh's grid are copied there"
        )
        self.create_button.clicked.connect(self.create_case)
        georef = QGroupBox("Georeference")
        form = QFormLayout(georef)
        form.addRow("CRS", self.crs)
        form.addRow("", self.crs_name)
        origin = QHBoxLayout()
        origin.addWidget(QLabel("X0"))
        origin.addWidget(self.x0, 1)
        origin.addWidget(QLabel("Y0"))
        origin.addWidget(self.y0, 1)
        form.addRow("Origin", origin)
        form.addRow("Rotation", self.rotation)
        row = QHBoxLayout()
        row.addWidget(self.rotation_slider, 1)
        row.addWidget(self.north_button)
        form.addRow("", row)
        form.addRow("", self.bearing)
        form.addRow("Vertical datum", self.datum)
        form.addRow("z = 0 at", self.z_offset)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.apply_button)
        form.addRow(buttons)

        # ---- domain
        self.draw_button = QPushButton("Draw on the map")
        self.draw_button.setToolTip(
            "Drag the domain's rectangle in the 2D top view; Shift + drag turns the model "
            "on the map about the domain's centre; Esc stops"
        )
        self.draw_button.clicked.connect(lambda: self.drawDomain.emit(self.case_id))
        self.extent = [_spin(-1e8, 1e8, 3, " m") for _ in range(4)]
        self.extent_button = QPushButton("Set B 10")
        self.extent_button.clicked.connect(self.set_extent)
        self.turn_to = _spin(-360.0, 360.0, 2, " °")
        self.turn_button = QPushButton("Turn")
        self.turn_button.setToolTip(
            "Turn the model on the map to this rotation, about the domain's centre (the "
            "domain stays where it is on the map)"
        )
        self.turn_button.clicked.connect(self.turn)
        self.turn_slider = _rotation_slider(
            "Drag to turn the model on the map about the domain's centre and see it as you "
            "go; it is written when let go"
        )
        self.turn_slider.valueChanged.connect(
            lambda v: self._slid(self.turn_slider, v, about_origin=False)
        )
        self.turn_slider.sliderReleased.connect(
            lambda: self._slid(self.turn_slider, self.turn_slider.value(), False, True)
        )
        domain = QGroupBox("Domain")
        form = QFormLayout(domain)
        form.addRow(self.draw_button)
        xs = QHBoxLayout()
        xs.addWidget(self.extent[0], 1)
        xs.addWidget(QLabel("…"))
        xs.addWidget(self.extent[1], 1)
        form.addRow("x", xs)
        ys = QHBoxLayout()
        ys.addWidget(self.extent[2], 1)
        ys.addWidget(QLabel("…"))
        ys.addWidget(self.extent[3], 1)
        form.addRow("y", ys)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.extent_button)
        form.addRow(row)
        row = QHBoxLayout()
        row.addWidget(self.turn_to, 1)
        row.addWidget(self.turn_button)
        form.addRow("Turn to", row)
        form.addRow("", self.turn_slider)

        # ---- background map
        self.source = _combo()
        self.source.addItems(list(BASEMAP_SOURCES))
        self.map_button = QPushButton("Show map")
        self.map_button.setToolTip(
            "A background map round the domain (an item: its properties set the margin, "
            "opacity and placement); shown in the set-up and over the results"
        )
        self.map_button.clicked.connect(self.show_map)
        background = QGroupBox("Background map")
        row = QHBoxLayout(background)
        row.addWidget(self.source, 1)
        row.addWidget(self.map_button)

        # ---- bathymetry
        self.bathy_source = _combo()
        for label, key in BATHYMETRY_CHOICES.items():
            self.bathy_source.addItem(label, key)
        self.bathy_source.setToolTip(
            "Download the bathymetry for the domain (no file needed). Best available: "
            "Kartverket in Norway (land and sea, to 1 m), EMODnet at sea in Europe "
            "(115 m), Copernicus on land (30 m, the world), NOAA ETOPO 2022 and GEBCO for "
            "the rest (450 m, the world); the coast where Copernicus' 30 m land has it. "
            "Or a file of yours"
        )
        self.bathy_source.currentIndexChanged.connect(lambda _i: self._source_changed())
        self.file_label = QLabel("No file chosen")
        self.file_label.setWordWrap(True)
        self.file_button = QPushButton("Choose…")
        self.file_button.clicked.connect(self.choose_bathymetry)
        self.file_crs = QLineEdit()
        self.file_crs.setPlaceholderText("the file's own, else the case's")
        self.file_crs.setToolTip(
            "The CRS of the file's coordinates (EPSG:4326 for longitude, latitude; "
            "'model' for model coordinates)"
        )
        self.method = _combo()
        self.method.addItems(list(METHODS))
        self.method.setToolTip(
            "How scattered soundings are carried onto the grid (a raster is sampled bilinearly)"
        )
        self.resolution = _combo()
        for label, key in RESOLUTIONS.items():
            self.resolution.addItem(label, key)
        self.resolution.setToolTip(
            "How fine geo.dat is: as DIVEMesh's cells (B 1), the finest the data has here "
            "(Kartverket 1 m in Norway, Copernicus 30 m on land, EMODnet 115 m, ETOPO and "
            "GEBCO 450 m; a file's own cells), or every so many metres. At most 4 million "
            "points: coarser where the domain would need more"
        )
        self.resolution.currentIndexChanged.connect(lambda _i: self._resolution_changed())
        self.spacing = _spin(0.0, 1e5, 3, " m")
        self.spacing.setPlaceholderText("metres between points")
        self.most_points = _spin(0.0, 1e9, 0, " points")
        self.most_points.setText("4000000")
        self.most_points.setToolTip(
            "geo.dat gets coarser where it would have more points than this (0: no limit). "
            "DIVEMesh reads, bins and interpolates every point and writes them out again "
            "for ParaView; geo.dat takes some 35 bytes a point (4 million: about 140 MB)"
        )
        self.most_points.editingFinished.connect(self._describe_resolution)
        self.resolution_note = QLabel()
        self.resolution_note.setWordWrap(True)
        self.resolution_note.setEnabled(False)
        self.depths = QCheckBox("The file gives depths (positive down)")
        self.lat_offset = _spin(0.0, 20.0, 2, " m")
        self.lat_offset.setPlaceholderText("0: as EMODnet has it")
        self.lat_offset.setToolTip(
            "EMODnet's depths are below the lowest astronomical tide (LAT); land heights "
            "are over mean sea level. How far LAT lies below mean sea level here (tide "
            "tables, the chart's datum notes; about half the spring tidal range) puts "
            "both on one zero, so the coast lies where it should"
        )
        # ---- a download's coast, and data of one's own over it
        self.nearshore = _combo()
        for label, key in NEARSHORE_CHOICES.items():
            self.nearshore.addItem(label, key)
        self.nearshore.setToolTip(
            "The bed between the coast (where Copernicus' 30 m land has it) and the "
            "first depths of the sea source that can be trusted (1.5 of its cells out: "
            "about 700 m for ETOPO and GEBCO, 170 m for EMODnet). A beach profile: "
            "A x^(2/3) deep at x metres from the coast, bent to meet the sea's data. "
            "The smoothest bed: from 0 m at the coast to the sea's data, for creeks, "
            "harbours and mudflats. At most 1 m deep: the coarse depths, held 0.1 to "
            "1 m deep next to the coast, as LAGOON did before"
        )
        self.nearshore.currentIndexChanged.connect(lambda _i: self.refresh())
        self.dean_a = _spin(0.01, 1.0, 3)
        self.dean_a.setValue(0.1)
        self.dean_a.setToolTip(
            "Dean's A [m^(1/3)], about 0.21 D^0.48 for a grain size D in mm: 0.07 for "
            "0.1 mm, 0.1 for 0.2 mm, 0.14 for 0.4 mm sand"
        )
        self.trust_depth = _spin(0.0, 50.0, 2, " m")
        self.trust_depth.setPlaceholderText("0: as the source has it")
        self.trust_depth.setToolTip(
            "The sea source's depths shallower than this are not trusted either and "
            "made again with the rest of the coast: ETOPO and GEBCO give tidal flats, "
            "harbours and creeks a flat 1 or 2 m (Mumbai: 2.5 m)"
        )
        self.overlay_list = QListWidget()
        self.overlay_list.setMaximumHeight(84)
        self.overlay_list.setToolTip(
            "Files of yours laid over the download, the lower over the higher, blended "
            "in at their edges: surveys, chart soundings, an intertidal terrain model "
            "from satellite waterlines, DeltaDTM. ICESat-2 ATL24 files (.h5, or a "
            "folder of them) guide the bed near the coast"
        )
        self.overlay_list.currentRowChanged.connect(
            lambda row: self.overlay_remove.setEnabled(row >= 0)
        )
        self.overlay_add = QPushButton("Add…")
        self.overlay_add.clicked.connect(self.add_overlay)
        self.overlay_remove = QPushButton("Remove")
        self.overlay_remove.clicked.connect(self.remove_overlay)
        self.overlay_remove.setEnabled(False)
        self.icesat2 = QCheckBox("ICESat-2 soundings (NASA ATL24; an Earthdata login)")
        self.icesat2.setToolTip(
            "Download ICESat-2's nearshore soundings for the domain (NASA ATL24, the "
            "world over; to 20-40 m in clear water, a few metres in turbid): they "
            "guide the bed near the coast. Needs a free NASA Earthdata login: "
            "EARTHDATA_TOKEN, or ~/.netrc with machine urs.earthdata.nasa.gov"
        )
        self._overlays: list[dict] = []
        self.geo_button = QPushButton("Make geo.dat")
        self.geo_button.setToolTip(
            "Interpolate the file onto a grid over the domain and write geo.dat in model "
            "coordinates (and G 10 1); then Run DIVEMesh"
        )
        self.geo_button.clicked.connect(lambda: self.make_geo_dat())
        bathymetry = QGroupBox("Bathymetry")
        form = QFormLayout(bathymetry)
        form.addRow("From", self.bathy_source)
        self.file_row = QWidget()
        file_form = QFormLayout(self.file_row)
        file_form.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(self.file_label, 1)
        row.addWidget(self.file_button)
        file_form.addRow("File", row)
        file_form.addRow("Its CRS", self.file_crs)
        file_form.addRow("Interpolation", self.method)
        file_form.addRow(self.depths)
        form.addRow(self.file_row)
        self.web_row = QWidget()
        self.web_form = web_form = QFormLayout(self.web_row)
        web_form.setContentsMargins(0, 0, 0, 0)
        web_form.addRow("Near the coast", self.nearshore)
        web_form.addRow("Dean's A", self.dean_a)
        web_form.addRow("Trust the sea from", self.trust_depth)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.overlay_add)
        buttons.addWidget(self.overlay_remove)
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.overlay_list)
        column.addLayout(buttons)
        web_form.addRow("Over it", column)
        web_form.addRow(self.icesat2)
        form.addRow(self.web_row)
        form.addRow("Resolution", self.resolution)
        self.spacing_label = QLabel("Spacing")
        form.addRow(self.spacing_label, self.spacing)
        form.addRow("Most points", self.most_points)
        form.addRow(self.resolution_note)
        self.lat_label = QLabel("LAT below MSL")
        form.addRow(self.lat_label, self.lat_offset)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.geo_button)
        form.addRow(row)
        # geo.dat made before the model was turned or moved: it no longer fits
        self.geo_state = QLabel()
        self.geo_state.setWordWrap(True)
        self.geo_state.setStyleSheet("color: #e07b39; font-weight: 600;")
        self.remake_button = QPushButton("Make geo.dat again")
        self.remake_button.setToolTip(
            "geo.dat from the same source, spacing and interpolation, for the model as it "
            "lies now; then Run DIVEMesh"
        )
        self.remake_button.clicked.connect(lambda: self.remake_geo_dat())
        form.addRow(self.geo_state)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.remake_button)
        form.addRow(row)
        self.geo_state.hide()
        self.remake_button.hide()

        #: what to do first, while the buttons wait for it (no case, no georeference)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: #e07b39; font-weight: 600;")
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.hint)
        self.start_button = QPushButton("New case from map…")
        self.start_button.setToolTip(
            "Find a place, start a case there with a domain and a map (File → New case from map)"
        )
        self.start_button.clicked.connect(lambda: self.newCase.emit())
        layout.addWidget(self.start_button)
        find = QGroupBox("Find the place")
        rows = QVBoxLayout(find)
        row = QHBoxLayout()
        row.addWidget(self.place, 1)
        row.addWidget(self.place_button)
        rows.addLayout(row)
        rows.addWidget(self.results)
        self.draft_box = QWidget()
        row = QHBoxLayout(self.draft_box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.draft, 1)
        row.addWidget(self.create_button)
        layout.addWidget(self.draft_box)
        layout.addWidget(find)
        for group in (georef, domain, background, bathymetry):
            layout.addWidget(group)
        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        # the fields narrow with the panel: every button stays in view
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self.refresh()

    # ------------------------------------------------------------- showing
    @property
    def case_id(self) -> str:
        return self.panel.case_id

    def _crs_text(self) -> str:
        data = self.crs.currentData()
        text = self.crs.currentText().strip()
        if data and text.startswith(str(data)):
            return str(data)
        return text.split("·")[0].strip()

    def _describe_crs(self, _text: str = "") -> None:
        text = self._crs_text()
        if not text:
            self.crs_name.setText("")
            return
        known = is_known(text)
        name = describe(text) if known else "not known: install pyproj for this CRS"
        self.crs_name.setText(name)

    def _describe_bearing(self, value: float) -> None:
        self.bearing.setText(f"x-axis to {(90.0 - value) % 360.0:.1f}° (compass)")

    def start_default(self) -> None:
        """No case yet: a case started on the map at Trondheim, on Kartverket's map
        (find another place with Find)."""
        if self.case_id or any(i.kind == "case" for i in self.session.scene):
            return
        try:
            self.session.new_case_from_map(DEFAULT_PLACE, length=2000.0)
        except (OSError, ValueError) as error:
            self.message.emit(str(error), True)
            return
        self.message.emit(
            "A case on the map at Trondheim: Find takes it elsewhere; Draw on the map, "
            "Make geo.dat, Run DIVEMesh",
            False,
        )

    def refresh(self) -> None:
        """The fields from the case's georef.json and B 10."""
        has_case = bool(self.case_id)
        for widget in (
            self.apply_button,
            self.place_button,
            self.draw_button,
            self.extent_button,
            self.map_button,
            self.file_button,
        ):
            widget.setEnabled(has_case)
        georef = self.session.data.georef(self.case_id) if has_case else None
        self.remove_button.setEnabled(georef is not None)
        self.turn_button.setEnabled(georef is not None)
        for slider in (self.rotation_slider, self.turn_slider):
            slider.setEnabled(georef is not None)
            if georef is not None and not slider.isSliderDown():
                slider.blockSignals(True)
                slider.setValue(round(_wrapped(georef.rotation_deg) * 10))
                slider.blockSignals(False)
        if not has_case:
            hint = (
                "Start a case on the map with File → New case from map…, or open one "
                "(File → Open case…): the map works on a case."
            )
        elif georef is None:
            hint = (
                "Find the place first: a place name or latitude, longitude, then Find "
                "(or choose the CRS and origin under Georeference, then Apply)."
            )
        else:
            hint = ""
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        self.start_button.setVisible(not has_case)
        draft = has_case and self.session.is_draft(self.case_id)
        self.draft.setText(
            "A draft started on the map (not in a folder of its own yet): find the place, "
            "draw the domain, add the bathymetry, then"
            if draft
            else ""
        )
        self.draft_box.setVisible(draft)
        web = self.bathy_source.currentData() != "file"
        self.file_row.setVisible(not web)
        self.web_row.setVisible(web)
        mode = self.nearshore.currentData()
        self.web_form.setRowVisible(self.dean_a, mode == "dean")
        self.web_form.setRowVisible(self.trust_depth, mode != "flat")
        self.overlay_remove.setEnabled(self.overlay_list.currentRow() >= 0)
        self._resolution_changed()
        emodnet = self.bathy_source.currentData() in ("best", "emodnet")
        self.lat_label.setVisible(emodnet)
        self.lat_offset.setVisible(emodnet)
        self.geo_button.setEnabled(
            has_case and (self._bathymetry is not None or (web and georef is not None))
        )
        self._show_geo_state(has_case)
        # the fields follow the files when those change, not while being typed in
        shown = (self.case_id, georef)
        if shown == self._shown_georef:
            georef_changed = False
        else:
            georef_changed = True
            self._shown_georef = shown
        for box in (self.x0, self.y0, self.rotation, self.z_offset, self.turn_to):
            box.blockSignals(True)
        if georef is None and georef_changed:  # another case, or none: empty fields
            self.crs.setCurrentIndex(-1)
            self.crs.setEditText("")
            for box in (self.x0, self.y0, self.rotation, self.z_offset, self.turn_to):
                box.setValue(0.0)
            self.datum.clear()
        if georef is not None and georef_changed:
            index = self.crs.findData(georef.crs)
            if index >= 0:
                self.crs.setCurrentIndex(index)
            else:
                self.crs.setEditText(georef.crs)
            self.x0.setValue(georef.origin[0])
            self.y0.setValue(georef.origin[1])
            self.rotation.setValue(georef.rotation_deg)
            self.turn_to.setValue(georef.rotation_deg)
            self.datum.setText(georef.vertical_datum)
            self.z_offset.setValue(georef.z_offset)
        for box in (self.x0, self.y0, self.rotation, self.z_offset, self.turn_to):
            box.blockSignals(False)
        self._describe_crs()
        self._describe_bearing(self.rotation.value())
        domain = self.session.data.backgrounds.domain(self.case_id) if has_case else None
        if domain is not None and (self.case_id, domain) != self._shown_domain:
            self._shown_domain = (self.case_id, domain)
            for box, value in zip(self.extent, domain[:4], strict=True):
                box.setValue(float(value))

    # ------------------------------------------------------------- actions
    def _run(self, action, done: str = "") -> bool:
        if not run_action(self, action, done, (*EXPECTED, CrsError)):
            return False
        self.refresh()
        return True

    def apply(self) -> None:
        crs = self._crs_text()
        if not crs:
            self.message.emit("Choose the CRS first (e.g. EPSG:25833)", True)
            return
        self._run(
            lambda: self.session.set_georef(
                crs,
                origin=(self.x0.value(), self.y0.value()),
                rotation_deg=self.rotation.value(),
                vertical_datum=self.datum.text().strip(),
                z_offset=self.z_offset.value(),
                case=self.case_id,
            ),
            "georef.json written",
        )

    def remove(self) -> None:
        self._run(lambda: self.session.clear_georef(case=self.case_id), "georef.json removed")

    def place_domain(self) -> None:
        """Find the place typed (a name, or latitude, longitude) and put the domain's
        centre there; with several places found, the list offers the others."""
        text = self.place.text().strip()
        if not text or not self.case_id:
            self.message.emit("Type a place name, or latitude, longitude", True)
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            found = search(text, near=self.session.location(self.case_id) or _DEFAULT_NEAR)
        except OSError as error:
            self.message.emit(f"{error} (offline? type latitude, longitude)", True)
            return
        finally:
            QApplication.restoreOverrideCursor()
        if not found:
            self.message.emit(f"Nothing found for {text!r}", True)
            return
        self.results.blockSignals(True)
        self.results.clear()
        for place in found:
            self.results.addItem(place.label(), place)
        self.results.setCurrentIndex(0)
        self.results.blockSignals(False)
        self.results.setVisible(len(found) > 1)
        self._place(found[0])

    def _result_chosen(self, index: int) -> None:
        place = self.results.itemData(index)
        if place is not None:
            self._place(place)

    def _place(self, place) -> None:
        from lagoonviz.core.geo.crs import fits

        before = self.session.data.georef(self.case_id)
        crs = None if before is not None else (self._crs_text() or None)
        if crs is not None and not fits(crs, place.lon, place.lat):
            crs = None  # the CRS picker's (another place's): the place's UTM zone instead
        done = f"{place.name}: the domain's centre is there"
        if not self._run(lambda: self.session.place_case(place, case=self.case_id, crs=crs)):
            return
        after = self.session.data.georef(self.case_id)
        if before is not None and after is not None and after.crs != before.crs:
            done += (
                f"; the CRS is now {after.crs} ({describe(after.crs)}): "
                f"{before.crs} is not meant for this place"
            )
        self.message.emit(done, False)

    def create_case(self) -> None:
        """The draft case into a folder of its own."""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Folder of the case (make one with New Folder; it must be empty)",
            str(Path.home()),
        )
        if not folder:
            return
        self._run(
            lambda: self.session.create_case(folder, case=self.case_id),
            f"The case is in {folder} now",
        )

    def set_extent(self) -> None:
        x0, x1, y0, y1 = (box.value() for box in self.extent)
        self._run(
            lambda: self.session.set_domain(x0, x1, y0, y1, case=self.case_id),
            "B 10 set (Save or Run DIVEMesh writes control.txt)",
        )

    def domain_drawn(self, box) -> None:
        """The domain dragged in the 2D view: B 10."""
        if not self.case_id:
            return
        x0, x1, y0, y1 = (float(v) for v in box)
        # round to the cell size, else to centimetres
        step = self.session.input_file("control.txt", self.case_id).value("B 1") or 0.01
        step = step if step > 0 else 0.01

        def snap(v):
            return round(round(v / step) * step, 6)

        x0, x1, y0, y1 = snap(x0), snap(x1), snap(y0), snap(y1)
        if x1 <= x0 or y1 <= y0:
            self.message.emit("The domain drawn is smaller than one cell", True)
            return
        for spin, value in zip(self.extent, (x0, x1, y0, y1), strict=True):
            spin.setValue(value)
        self.set_extent()

    def model_turned(self, angle: float, centre) -> None:
        """Shift + drag in the 2D view: the model turned on the map."""
        georef = self.session.data.georef(self.case_id) if self.case_id else None
        if georef is None:
            self.message.emit("Set the georeference first (Apply)", True)
            return
        self._run(
            lambda: self.session.turn_model(
                georef.rotation_deg + angle, about=centre, case=self.case_id
            ),
            f"Turned the model by {angle:+.1f}°",
        )

    def _slid(self, slider: QSlider, value: int, about_origin: bool, released=False) -> None:
        """A rotation slider moved: while it is dragged the model is shown turned on
        the map (the georeference's rotation about the middle of the view, or the
        model about the domain's centre); let go (or moved by the keys), it is
        written."""
        if not self.case_id:
            self._pivot = None
            return
        georef = self.session.data.georef(self.case_id)
        degrees = value / 10.0
        field = self.rotation if about_origin else self.turn_to
        field.blockSignals(True)
        field.setValue(degrees)
        field.blockSignals(False)
        if about_origin:
            self._describe_bearing(degrees)
        if georef is None:
            return
        domain = self.session.data.backgrounds.domain(self.case_id)
        middle = ((domain[0] + domain[1]) / 2, (domain[2] + domain[3]) / 2) if domain else None
        if about_origin:  # the middle of the view, fixed for the whole drag
            if self._pivot is None:
                found = self.view_centre() if self.view_centre is not None else None
                self._pivot = found if found is not None else middle
            about = self._pivot
        else:
            about = middle
        dragging = slider.isSliderDown() and not released
        if not dragging:
            self._pivot = None
        if dragging:
            try:
                self.session.try_rotation(degrees, about, case=self.case_id)
            except ValueError as error:
                self.message.emit(str(error), True)
            return
        if abs(_wrapped(georef.rotation_deg - degrees)) < 1e-9:
            self.session.try_rotation(None, case=self.case_id)
            return

        def keep():
            if about_origin:
                self.session.set_rotation(degrees, about=about, case=self.case_id)
            else:
                self.session.turn_model(degrees, case=self.case_id)
            self.session.try_rotation(None, case=self.case_id)

        what = "the georeference" if about_origin else "the model"
        self._run(keep, f"Turned {what} to {degrees:.1f}°")

    def turn(self) -> None:
        self._run(
            lambda: self.session.turn_model(self.turn_to.value(), case=self.case_id),
            f"Turned the model to {self.turn_to.value():.2f}°",
        )

    def show_map(self) -> None:
        """A background map item for the case (or the existing one, its map changed)."""
        if self.session.data.georef(self.case_id) is None:
            self.message.emit("Set the georeference first (CRS and origin, Apply)", True)
            return
        source = self.source.currentText()
        found = [
            i
            for i in self.session.scene
            if i.kind == "basemap"
            and (found_case := self.session.data.case_item(i.id)) is not None
            and found_case.id == self.case_id
        ]
        if found:
            item = found[0]
            if source in ("GeoTIFF file", "Tile server URL") and not item.properties.get("file"):
                self._ask_map_file(item.id, source)
            self.session.set_property(item.id, "source", source)
            if not item.visible:
                self.session.set_visible(item.id, True)
        else:
            item_id = self.session.add_background_map(source, case=self.case_id)
            if source in ("GeoTIFF file", "Tile server URL"):
                self._ask_map_file(item_id, source)
        self.message.emit(f"{source}: fetching the map round the domain…", False)

    def _ask_map_file(self, item_id: str, source: str) -> None:
        if source == "GeoTIFF file":
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "A georeferenced picture (orthophoto, chart)",
                str(Path.home()),
                "GeoTIFF (*.tif *.tiff)",
            )
        else:
            chosen = QGuiApplication.clipboard().text().strip()
            if "{z}" not in chosen:
                chosen = ""
                self.message.emit(
                    "Give the tile URL ({z}, {x}, {y}) in the item's File or URL", False
                )
        if chosen:
            self.session.set_property(item_id, "file", chosen)

    def choose_bathymetry(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Bathymetry or terrain",
            str(self.session.data.case_folder(self.case_id) or Path.home()),
            "Bathymetry (*.tif *.tiff *.asc *.xyz *.txt *.csv *.dat *.pts);;All files (*)",
        )
        if not chosen:
            return
        self._bathymetry = Path(chosen)
        self.file_label.setText(self._bathymetry.name)
        self.file_label.setToolTip(chosen)
        self.refresh()

    def _source_changed(self) -> None:
        self.refresh()

    def add_overlay(self) -> None:
        """Files of one's own to lay over the download: asked for, then how each is
        read (ICESat-2 files need nothing more)."""
        from lagoonviz.core.geo import icesat2

        chosen, _ = QFileDialog.getOpenFileNames(
            self,
            "Over the download",
            str(self.session.data.case_folder(self.case_id) or Path.home()),
            "Bathymetry (*.tif *.tiff *.asc *.xyz *.txt *.csv *.dat *.pts *.emo *.h5);;"
            "All files (*)",
        )
        for path in chosen:
            if icesat2.is_atl24(path):
                spec = {"path": path, "crs": None, "depths": False, "below_msl": 0.0}
            else:
                dialog = OverlayDialog(Path(path).name, self, path)
                if dialog.exec() != QDialog.Accepted:
                    continue
                spec = dialog.spec(path)
            self._overlays.append(spec)
            item = QListWidgetItem(describe_overlay(spec))
            item.setToolTip(path)
            self.overlay_list.addItem(item)
        self.refresh()

    def remove_overlay(self) -> None:
        row = self.overlay_list.currentRow()
        if row < 0:
            return
        self.overlay_list.takeItem(row)
        del self._overlays[row]
        self.refresh()

    def geo_dat_state(self) -> str:
        """Why the case's geo.dat no longer fits it ("" when it does or is not known)."""
        if not self.case_id:
            return ""
        try:
            return self.session.geo_dat_state(self.case_id)
        except (ValueError, OSError, CrsError):
            return ""

    def _show_geo_state(self, has_case: bool) -> None:
        state = self.geo_dat_state() if has_case else ""
        busy = getattr(self, "_geo_runner", None) is not None
        self.geo_state.setText(
            f"{state[0].upper()}{state[1:]}: make it again before running DIVEMesh."
            if state
            else ""
        )
        self.geo_state.setVisible(bool(state))
        self.remake_button.setVisible(bool(state))
        self.remake_button.setEnabled(bool(state) and not busy)

    def remake_geo_dat(self, then=None) -> bool:
        """geo.dat again from what it was made from, for the model as it lies now
        (in a worker thread, with a progress bar); ``then()`` after it is made."""
        try:
            job = self.session.remake_geo_dat_job(self.case_id)
        except (ValueError, OSError, CrsError) as error:
            self.message.emit(str(error), True)
            return False
        self._start_geo_job(job, self.session.data.case_folder(self.case_id) / "geo.dat", then)
        return True

    def _most_points(self) -> int | None:
        """The most points asked for: None for the default (4 million), 0 no limit."""
        from lagoonviz.core.geo.bathy import MOST_POINTS

        most = int(self.most_points.value())
        return None if most == MOST_POINTS else most

    def _spacing(self):
        """geo.dat's spacing as chosen: None (B 1), "finest", or metres."""
        key = self.resolution.currentData()
        if key == "every":
            return self.spacing.value() or None
        return key

    def _resolution_changed(self) -> None:
        every = self.resolution.currentData() == "every"
        self.spacing_label.setVisible(every)
        self.spacing.setVisible(every)
        self._describe_resolution()

    def _describe_resolution(self) -> None:
        """What the resolution chosen gives here: the finest the sources have over the
        domain, and about how many points."""
        from lagoonviz.core.geo.bathy import WEB, finest_web

        most = int(self.most_points.value())

        text = ""
        key = self.bathy_source.currentData()
        if self.case_id and self.resolution.currentData() == "finest":
            georef = self.session.data.georef(self.case_id)
            domain = self.session.data.backgrounds.domain(self.case_id)
            if key in WEB and georef is not None and domain is not None:
                try:
                    finest, label = finest_web(key, georef, domain[:4])
                except Exception:  # noqa: BLE001 (nothing known: nothing said)
                    finest = None
                if finest:
                    area = (domain[1] - domain[0] + 4 * finest) * (
                        domain[3] - domain[2] + 4 * finest
                    )
                    points = area / finest**2
                    text = f"Finest here: {finest:g} m ({label}), about {points:,.0f} points"
                    if most > 0 and points > most:
                        coarser = (area / most) ** 0.5
                        text = (
                            f"Finest here: {finest:g} m ({label}); the domain needs every "
                            f"{coarser:.1f} m or more to stay under {most:,} points"
                        )
                    elif points * 35 > 1e9:
                        text += f" (geo.dat about {points * 35 / 1e9:.1f} GB)"
            elif key == "file":
                text = "The file's own spacing: its cells, or the distance between its points"
        self.resolution_note.setText(text)
        self.resolution_note.setVisible(bool(text))

    def make_geo_dat(self, then=None) -> bool:
        """Ask where geo.dat is stored (a draft case moves to that folder), then make
        it, downloaded for the domain or from the file chosen, in a worker thread with
        a progress bar (Cancel keeps the geo.dat there was); ``then()`` once it is
        made. False if it was not started."""
        key = self.bathy_source.currentData()
        if key == "file" and self._bathymetry is None:
            self.message.emit("Choose the bathymetry file in the Map tab first", True)
            return False
        chosen = self._where_geo_dat()
        if chosen is None:
            return False
        spacing = self._spacing()
        try:
            if key == "file":
                job = self.session.geo_dat_job(
                    self._bathymetry,
                    crs=self.file_crs.text().strip() or None,
                    method=METHODS[self.method.currentText()],
                    spacing=spacing,
                    depths=self.depths.isChecked(),
                    case=self.case_id,
                    most_points=self._most_points(),
                )
            else:
                mode = self.nearshore.currentData()
                job = self.session.geo_dat_job(
                    key,
                    spacing=spacing,
                    case=self.case_id,
                    lat_below_msl=self.lat_offset.value() if key in ("best", "emodnet") else 0.0,
                    most_points=self._most_points(),
                    nearshore=mode,
                    dean_a=self.dean_a.value() if mode == "dean" else None,
                    trust_depth=(self.trust_depth.value() or None) if mode != "flat" else None,
                    overlays=list(self._overlays) or None,
                    icesat2=self.icesat2.isChecked(),
                )
        except (ValueError, OSError, CrsError) as error:
            self.message.emit(str(error), True)
            return False
        self._start_geo_job(job, chosen, then)
        return True

    def _start_geo_job(self, job, chosen: Path, then=None) -> None:
        """Run a geo.dat job in a worker thread, with a progress bar; ``then()`` once
        geo.dat is made."""
        dialog = QProgressDialog("Making geo.dat…", "Cancel", 0, 1000, self)
        dialog.setWindowTitle("geo.dat")
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setValue(0)
        stop = threading.Event()
        runner = _Runner(self)
        runner.progressed.connect(
            lambda value, text: (dialog.setValue(value), dialog.setLabelText(text))
        )
        runner.done.connect(lambda error: self._geo_dat_done(job, error, dialog, chosen, then))
        dialog.canceled.connect(lambda: stop.set())

        def progress(fraction: float, text: str) -> None:
            if stop.is_set():
                raise Cancelled()
            runner.progressed.emit(int(round(1000 * fraction)), text)

        def work() -> None:
            try:
                job.run(progress)
            except BaseException as error:  # noqa: BLE001 (reported in the window)
                runner.done.emit(error)
                return
            runner.done.emit(None)

        self._geo_runner = runner  # kept until done
        thread = threading.Thread(target=work, name="lagoon-geo.dat", daemon=True)
        hold(thread, dialog, runner, progress, work)
        thread.start()

    def _geo_dat_done(self, job, error, dialog, chosen: Path, then=None) -> None:
        """Back in the window's thread: G 10 1 and the message, or why not."""
        dialog.close()
        self._geo_runner = None
        if isinstance(error, Cancelled):
            self.message.emit("Cancelled: geo.dat is as it was", False)
            return
        if error is not None:
            log.warning("geo.dat: %s", error)
            self.message.emit(str(error) or type(error).__name__, True)
            return
        try:
            count = job.finish()
        except (ValueError, OSError) as failed:
            self.message.emit(str(failed), True)
            return
        self.refresh()
        folder = self.session.data.case_folder(self.case_id)
        stored = folder / "geo.dat"
        note = ""
        if chosen.resolve() != stored.resolve():  # elsewhere, or another name: a copy
            import shutil

            try:
                shutil.copyfile(stored, chosen)
                note = f", a copy as {chosen}"
            except OSError as failed:
                note = f" (the copy as {chosen} failed: {failed})"
        sources = " and ".join(self.session.geo_sources) or "the file"
        step = float(job.xs[1] - job.xs[0]) if len(job.xs) > 1 else 0.0
        every = f" every {step:g} m"
        if job.finest and step > job.finest * 1.001:
            every += f" (the data has {job.finest:g} m; held to the most points asked for)"
        self.message.emit(
            f"geo.dat: {count:,} points{every} from {sources}, stored in {folder}{note}; "
            "G 10 1 in control.txt. Now Run DIVEMesh",
            False,
        )
        if then is not None:
            then()

    def _where_geo_dat(self) -> Path | None:
        """Where geo.dat is stored, asked in a save dialog; None: cancelled.

        DIVEMesh reads geo.dat in the case folder: a draft case (started on the map)
        moves to the folder chosen, with its input files and georef.json; for a case
        with its own folder the dialog starts there, and a place elsewhere (or another
        name) gets a copy."""
        folder = self.session.data.case_folder(self.case_id)
        if folder is None:
            return None
        draft = self.session.is_draft(self.case_id)
        start = Path.home() / "geo.dat" if draft else folder / "geo.dat"
        title = (
            "Store geo.dat: the case goes to this folder (with control.txt, ctrl.txt, georef.json)"
            if draft
            else "Store geo.dat (DIVEMesh reads the one in the case folder)"
        )
        chosen, _ = QFileDialog.getSaveFileName(
            self, title, str(start), "geo.dat (*.dat);;All files (*)"
        )
        if not chosen:
            return None
        chosen = Path(chosen)
        target = chosen.parent
        if draft:
            clashes = self.session.case_file_clashes(target, self.case_id)
            clashes = [c for c in clashes if c != "geo.dat"]  # the dialog asked already
            if clashes:
                answer = QMessageBox.question(
                    self,
                    "Store geo.dat",
                    f"{target} already has {', '.join(clashes)}. Put this case there and "
                    "overwrite them?",
                    QMessageBox.Yes | QMessageBox.Cancel,
                    QMessageBox.Cancel,
                )
                if answer != QMessageBox.Yes:
                    return None
            if not self._run(
                lambda: self.session.create_case(target, case=self.case_id, overwrite=True),
                f"The case is in {target} now",
            ):
                return None
        return chosen
