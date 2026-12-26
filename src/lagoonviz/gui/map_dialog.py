# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File → Export to map or GIS, "One item": what of the results, when, and as which file for
Google Earth or GIS (:mod:`lagoonviz.core.map_export`)."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QDate, QDateTime, Qt, QTime, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDateTimeEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.geo.crs import describe
from lagoonviz.core.map_export import best_item, exportable, unit_of

#: name, ending, the option ``areas``, what it is good for
FORMATS = (
    ("Google Earth (.kmz)", ".kmz", "", "A picture on the ground, with its colour bar"),
    ("GeoTIFF: the values (.tif)", ".tif", "", "For QGIS and ArcGIS: a value in every pixel"),
    ("Areas by value (.geojson)", ".geojson", "classes", "Polygons: 0.5 to 1 m deep, ..."),
    ("Where the water is (.geojson)", ".geojson", "water", "The outline of the flooded area"),
)
#: outputs that go on the time slider unless asked otherwise
USUAL = 60


class MapDialog(QDialog):
    """The choices of an export; :meth:`options` as ``session.export_map`` takes them."""

    #: the case has no place on the Earth: its Map tab is wanted
    placeWanted = Signal(str)

    def __init__(self, session, item: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self.setObjectName("mapDialog")
        self.setWindowTitle("Export to map")
        self.setMinimumWidth(560)
        data = session.data
        self.item, self.variable, self.kind, self.when = (QComboBox() for _ in range(4))
        for box, name in (
            (self.item, "mapItem"),
            (self.variable, "mapVariable"),
            (self.kind, "mapFormat"),
            (self.when, "mapWhen"),
        ):
            box.setObjectName(name)
        cases = sum(i.kind == "case" for i in session.scene)
        for one in session.scene:
            if exportable(data, one.id):
                owner = data.case_item(one.id)
                name = f"{owner.name}: {one.name}" if cases > 1 and owner else one.name
                self.item.addItem(name, one.id)
        for name, ending, areas, help_ in FORMATS:
            self.kind.addItem(name, (ending, areas))
            self.kind.setItemData(self.kind.count() - 1, help_, Qt.ToolTipRole)
        self.every = QSpinBox()
        self.every.setObjectName("mapEvery")
        self.every.setRange(1, 100_000)
        self.every.setPrefix("every ")
        self.every.setToolTip("1: every output, 2: every other one, ...")
        self.start = QDateTimeEdit(QDateTime(QDate(2000, 1, 1), QTime(0, 0)))
        self.start.setObjectName("mapStart")
        self.start.setDisplayFormat("yyyy-MM-dd HH:mm")
        self.start.setCalendarPopup(True)
        self.start.setToolTip("The time slider needs a date: that of t = 0 (UTC)")
        self.spacing = QDoubleSpinBox()
        self.spacing.setObjectName("mapSpacing")
        self.spacing.setRange(0.0, 1e5)
        self.spacing.setDecimals(3)
        self.spacing.setSuffix(" m")
        self.spacing.setSpecialValueText("as the grid")
        self.crs = QLineEdit()
        self.crs.setObjectName("mapCrs")
        self.crs.setToolTip("An EPSG code (EPSG:25833, EPSG:4326: longitude and latitude)")
        self.levels = QLineEdit()
        self.levels.setObjectName("mapLevels")
        self.levels.setPlaceholderText("round values")
        self.levels.setToolTip("The limits between the areas, as 0.5, 1, 2")
        self.path = QLineEdit()
        self.path.setObjectName("mapPath")
        browse = QPushButton("Choose…")
        browse.setAutoDefault(False)
        browse.clicked.connect(self._browse)
        self.note = QLabel()
        self.note.setObjectName("mapNote")
        self.note.setWordWrap(True)
        self.place = QPushButton("Set its place on the map…")
        self.place.setObjectName("mapPlace")
        self.place.setAutoDefault(False)
        self.place.clicked.connect(lambda: self.placeWanted.emit(self.item.currentData() or ""))
        when = QHBoxLayout()
        when.addWidget(self.when, 1)
        when.addWidget(self.every)
        where = QHBoxLayout()
        where.addWidget(self.path, 1)
        where.addWidget(browse)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.form.addRow("What", self.item)
        self.form.addRow("Values", self.variable)
        self.form.addRow("As", self.kind)
        self.form.addRow("When", when)
        self.form.addRow("t = 0 is at", self.start)
        self.form.addRow("Limits", self.levels)
        self.form.addRow("Pixels", self.spacing)
        self.form.addRow("CRS", self.crs)
        self.form.addRow("File", where)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Save).setText("Export")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(self.form)
        layout.addWidget(self.note)
        layout.addWidget(self.place, 0, Qt.AlignLeft)
        layout.addStretch(1)
        layout.addWidget(self.buttons)
        self._typed = False
        self.path.textEdited.connect(self._path_typed)
        chosen = item if item and self.item.findData(item) >= 0 else best_item(data)
        self.item.setCurrentIndex(max(self.item.findData(chosen), 0))
        self.item.currentIndexChanged.connect(lambda _i: self._item_chosen())
        for box in (self.variable, self.kind, self.when):
            box.currentIndexChanged.connect(lambda _i: self._tell())
        self.every.valueChanged.connect(lambda _v: self._tell())
        for line in (self.crs, self.levels):
            line.textChanged.connect(lambda _t: self._tell())
        self.spacing.valueChanged.connect(lambda _v: self._tell())
        self._item_chosen()

    # ------------------------------------------------------------- what is chosen
    @property
    def ending(self) -> str:
        return self.kind.currentData()[0]

    @property
    def of_water(self) -> bool:
        return self.kind.currentData()[1] == "water"

    def _path_typed(self, _text: str) -> None:
        self._typed = True

    def _item_chosen(self) -> None:
        """The variables and the outputs of the item."""
        data, item = self.session.data, self.item.currentData()
        self.variable.blockSignals(True)
        self.variable.clear()
        self.when.blockSignals(True)
        self.when.clear()
        if item:
            now = str(self.session.scene.get(item).properties.get("variable", "none"))
            for name in data.variable_choices(item):
                if name != "none":
                    unit = unit_of(name)
                    self.variable.addItem(f"{name} [{unit}]" if unit else name, name)
            self.variable.setCurrentIndex(max(self.variable.findData(now), 0))
            dataset = data.dataset(item)
            still = dataset.role == "statistics" or getattr(dataset, "still", False) is True
            count = 1 if still else len(dataset)
            time = self.session.scene.time
            shown = f"t = {time:.4g} s" if data.time_in_seconds() else f"output {time:g}"
            self.when.addItem("the map of the whole run" if still else f"now ({shown})", "now")
            if count > 1:
                self.when.addItem(f"over the run ({count} outputs)", "run")
                self.every.setValue(max(round(count / USUAL), 1))
        self.when.setEnabled(self.when.count() > 1)
        self.variable.blockSignals(False)
        self.when.blockSignals(False)
        self._tell()

    def _suggested(self) -> Path:
        data, item = self.session.data, self.item.currentData()
        folder = data.case_folder(item) if item else None
        folder = Path(folder) if folder is not None else Path.home()
        what = "water" if self.of_water else str(self.variable.currentData() or "map")
        name = re.sub(r"[^\w.-]+", "_", f"{folder.name}_{what}")
        return folder / f"{name}{self.ending}"

    def _tell(self) -> None:
        """The rows that count for the format; what comes out, or what is missing."""
        run = self.when.currentData() == "run"
        self.form.setRowVisible(4, run and self.ending == ".kmz")
        self.form.setRowVisible(5, self.ending == ".geojson" and not self.of_water)
        self.form.setRowVisible(6, self.ending == ".tif")
        self.form.setRowVisible(7, self.ending == ".tif")
        self.every.setVisible(run)
        self.variable.setEnabled(not self.of_water)
        if not self._typed:
            self.path.setText(str(self._suggested()))
        else:
            self.path.setText(str(self.target()))
        text, fine, placed = "", False, True
        item = self.item.currentData()
        georef = self.session.data.place(item) if item else None
        if georef is None and item:
            placed = False
            text = (
                "This case has no place on the Earth yet: its coordinate system (CRS) and where "
                "the model's (0, 0) lies in it."
            )
        elif not item:
            text = "Nothing to put on a map: open a case with a free surface or a bed."
        else:
            try:
                job = self.job()
                fine = True
                text = self._summary(job, georef)
            except ValueError as error:
                text = str(error)
        self.crs.setPlaceholderText(georef.crs if georef is not None else "")
        self.note.setText(text)
        self.place.setVisible(not placed)
        self.buttons.button(QDialogButtonBox.Save).setEnabled(fine)

    def _summary(self, job, georef) -> str:
        parts = [f"The case lies in {describe(georef.crs)}."]
        n = len(job.times)
        if n > 1:
            if self.ending == ".kmz":
                parts.append(f"{n} pictures on the time slider (Google Earth Pro on a computer).")
            elif self.ending == ".tif":
                parts.append(f"{n} files, the time in their names.")
            else:
                parts.append(f"{n} outputs in one file, each area with its time.")
        elif job.dataset.role == "free_surface":
            parts.append(
                "The highest depths of the run: Maps of the whole run, or for Google Earth "
                "Add → Statistics first, then this."
            )
        return " ".join(parts)

    def _limits(self) -> list[float] | None:
        text = self.levels.text().strip()
        if not text or self.ending != ".geojson" or self.of_water:
            return None
        try:
            return [float(v) for v in re.split(r"[;\s]+|,\s+|,(?=\S)", text) if v]
        except ValueError:
            raise ValueError("Limits: numbers with commas between, as 0.5, 1, 2") from None

    def target(self) -> Path:
        path = Path(self.path.text().strip() or str(self._suggested())).expanduser()
        for _name, ending, _areas, _help in FORMATS:
            if path.suffix.lower() == ending:
                return path.with_suffix(self.ending)
        return path.with_name(path.name + self.ending)

    def options(self) -> dict:
        """What ``session.export_map`` takes besides the file."""
        out: dict = {"item": self.item.currentData() or ""}
        if self.of_water:
            out["areas"] = "water"
        else:
            out["variable"] = str(self.variable.currentData() or "")
        if self.when.currentData() == "run":
            data = self.session.data
            known = data.dataset_times(data.dataset(out["item"]))
            out["times"] = [round(float(t), 6) for t in known[:: self.every.value()]]
            if self.ending == ".kmz":
                out["start"] = self.start.dateTime().toString("yyyy-MM-ddTHH:mm")
        limits = self._limits()
        if limits is not None:
            out["levels"] = limits
        if self.ending == ".tif":
            if self.spacing.value() > 0:
                out["spacing"] = self.spacing.value()
            if self.crs.text().strip():
                crs = self.crs.text().strip()
                out["crs"] = f"EPSG:{crs}" if crs.isdigit() else crs
        return out

    def job(self):
        return self.session.map_export(self.target(), **self.options())

    def _browse(self) -> None:
        name = self.kind.currentText()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export to map", str(self.target()), f"{name.partition(' (')[0]} (*{self.ending})"
        )
        if path:
            self._typed = True
            self.path.setText(path)
            self.path.setText(str(self.target()))


__all__ = ["MapDialog"]
