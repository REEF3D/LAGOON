# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File → Export to map or GIS, "Maps of the whole run": which maps, when, where to, in which
coordinate system."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from lagoon_format.geo import epsg_code
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import difference
from lagoonviz.core import gis_export as gis
from lagoonviz.core.geo.crs import COMMON, describe, is_known

#: the folder in the case the maps go to unless another is chosen
FOLDER = "LAGOON_GIS"
#: maps shown as a tick each, at most (an output with dozens of arrays: the first)
_MOST = 24


class GisDialog(QDialog):
    """:meth:`options` as :meth:`Session.export_gis` takes them, the folder among them."""

    def __init__(self, session, case_id: str, folder: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session, self.case_id = session, case_id
        self.setObjectName("gisDialog")
        self.setWindowTitle("Maps of the whole run")
        self.setMinimumWidth(740)
        data = session.data
        self.case = data.case(case_id)
        self.place = data.place(case_id)
        self.of = QComboBox()
        self.of.setObjectName("gisOf")
        for dataset in gis.sources(self.case):
            self.of.addItem(dataset.label, dataset.key)
        if not self.of.count():
            self.of.addItem("the bed", "")
        self.when = QComboBox()
        self.when.setObjectName("gisWhen")
        self.when.addItem("the time shown", gis.NOW)
        self.when.addItem("the whole run: highest level, depth, speed, ...", gis.RUN)
        self.when.addItem("every output, a file each", gis.EACH)
        found = self.dataset()
        if found is not None and len(data.dataset_times(found)) > 1:
            self.when.setCurrentIndex(1)
        self.every = QSpinBox()
        self.every.setObjectName("gisEvery")
        self.every.setRange(1, 1_000_000)
        self.every.setPrefix("each ")
        self.every.setSuffix(". output")
        when = QHBoxLayout()
        when.addWidget(self.when, 1)
        when.addWidget(self.every)
        self.boxes: dict[str, QCheckBox] = {}
        self.maps = QGridLayout()
        self.areas = QCheckBox("Area under water, divided at depths of")
        self.areas.setObjectName("gisAreas")
        self.areas.setChecked(True)
        self.depths = QLineEdit()
        self.depths.setObjectName("gisDepths")
        self.depths.setPlaceholderText("undivided")
        self.depths.setMinimumWidth(110)
        self.depths.setToolTip("Depths in metres, as 0.5, 1, 2: an area for each step")
        areas = QHBoxLayout()
        areas.addWidget(self.areas)
        areas.addWidget(self.depths, 1)
        areas.addWidget(QLabel("m"))
        self.contours = QDoubleSpinBox()
        self.contours.setObjectName("gisContours")
        self.contours.setDecimals(3)
        self.contours.setRange(0.0, 1e5)
        self.contours.setPrefix("every ")
        self.contours.setSuffix(" m")
        self.contours.setSpecialValueText("none")
        self.places = QCheckBox("Gauges, sections and discharge lines")
        self.places.setChecked(True)
        self.shapefiles = QCheckBox("Write the shapes as shapefiles too")
        self.shapefiles.setObjectName("gisShapefiles")
        self.shapefiles.setToolTip("Besides the GeoPackage, for software that cannot open one")
        self.crs = QComboBox()
        self.crs.setObjectName("gisCrs")
        self.crs.setEditable(True)
        self.crs.setInsertPolicy(QComboBox.NoInsert)
        own = self.place.crs if self.place is not None else ""
        if own:
            self.crs.addItem(f"{own}  ·  {describe(own)} (the case's)", own)
        else:
            self.crs.addItem("not known: the coordinates of the case's files", "")
        for code, name in COMMON.items():
            if code != epsg_code(own):
                self.crs.addItem(f"EPSG:{code}  ·  {name}", f"EPSG:{code}")
        self.crs.setToolTip(
            "Any EPSG code. The case's is set in Set-up, Map; for a case without one: that of "
            "the coordinates in its files"
        )
        self.cell = QDoubleSpinBox()
        self.cell.setObjectName("gisCell")
        self.cell.setDecimals(3)
        self.cell.setRange(0.0, 1e6)
        self.cell.setSuffix(" m")
        self.cell.setSpecialValueText("as the grid's cells")
        self.folder = QLineEdit(folder)
        self.folder.setObjectName("gisFolder")
        choose = QPushButton("…")
        choose.setAutoDefault(False)
        choose.clicked.connect(self._choose)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder, 1)
        folder_row.addWidget(choose)
        self.name = QLineEdit(session.scene.get(case_id).name.removesuffix(".lagoon"))
        self.name.setObjectName("gisName")
        self.name.setToolTip("How the files' names begin")
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setEnabled(False)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.form.addRow("Of", self.of)
        self.form.addRow("When", when)
        self.form.addRow("Maps (GeoTIFF)", self.maps)
        self.form.addRow("Shapes (GeoPackage)", areas)
        self.form.addRow("", self.places)
        self.form.addRow("", self.shapefiles)
        self.form.addRow("Contours of the bed", self.contours)
        self.form.addRow("Coordinate system", self.crs)
        self.form.addRow("Pixel", self.cell)
        self.form.addRow("Folder", folder_row)
        self.form.addRow("Name", self.name)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Export")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(self.form)
        layout.addWidget(self.note)
        layout.addWidget(self.buttons)
        self.of.currentIndexChanged.connect(lambda _i: self._list_maps())
        self.when.currentIndexChanged.connect(lambda _i: self._list_maps())
        self.every.valueChanged.connect(lambda _v: self._tell())
        self.cell.valueChanged.connect(lambda _v: self._tell())
        self.crs.editTextChanged.connect(lambda _t: self._tell())
        self.depths.textChanged.connect(lambda _t: self._tell())
        self.folder.textChanged.connect(lambda _t: self._tell())
        self._list_maps()

    # ------------------------------------------------------------- what is chosen
    def dataset(self):
        key = self.of.currentData()
        return next((d for d in gis.sources(self.case) if d.key == key), None)

    def system(self) -> str:
        """The coordinate system chosen or typed ("" : not known)."""
        text = self.crs.currentText().strip()
        k = self.crs.findText(text)
        if k >= 0:
            return str(self.crs.itemData(k) or "")
        text = text.partition("·")[0].strip()
        code = epsg_code(text)
        return text if code is None else f"EPSG:{code}"

    def _choose(self) -> None:
        found = QFileDialog.getExistingDirectory(self, "Folder for the maps", self.folder.text())
        if found:
            self.folder.setText(found)

    def _depths(self) -> list[float]:
        text = self.depths.text().replace(";", " ")
        text = text.replace(", ", " ") if ". " not in text else text
        words = [w.strip(",") for w in text.split()]
        if len(words) == 1 and words[0].count(",") > 0:  # "0.5,1,2", or one "0,5"
            word = words[0]
            words = word.split(",") if "." in word or word.count(",") > 1 else [word]
        return [float(w.replace(",", ".")) for w in words if w]

    # ------------------------------------------------------------- shown
    def _list_maps(self) -> None:
        for box in self.boxes.values():
            self.maps.removeWidget(box)
            box.hide()
            box.deleteLater()
        self.boxes = {}
        dataset, when = self.dataset(), self.when.currentData()
        listed, usual = gis.offered(self.case, dataset, when), gis.USUAL[when]
        for k, (name, (what, _unit)) in enumerate(list(listed.items())[:_MOST]):
            box = QCheckBox(what)
            box.setObjectName(f"gis_{name}")
            box.setChecked(name in usual)
            box.toggled.connect(lambda _on: self._tell())
            self.boxes[name] = box
            self.maps.addWidget(box, k // 2, k % 2)
        self.every.setVisible(when == gis.EACH)
        self._tell()

    def _tell(self) -> None:
        """How large and how many the maps are, or what is missing."""
        ok = self.buttons.button(QDialogButtonBox.Ok)
        try:
            text = self._said()
        except ValueError as error:
            self.note.setText(str(error))
            ok.setEnabled(False)
            return
        self.note.setText(text)
        ok.setEnabled(True)

    def _said(self) -> str:
        crs = self.system()
        if crs and epsg_code(crs) is None and not is_known(crs):
            raise ValueError(f"{crs} is no coordinate system LAGOON knows: type one as EPSG:25832")
        if not self.folder.text().strip():
            raise ValueError("Choose a folder for the maps")
        try:
            self._depths()
        except ValueError:
            raise ValueError("Depths are numbers, as 0.5, 1, 2") from None
        chosen = [n for n, box in self.boxes.items() if box.isChecked()]
        dataset, when = self.dataset(), self.when.currentData()
        parts = []
        if dataset is not None:
            times = np.asarray(self.session.data.dataset_times(dataset))
            unit = " s" if self.session.data.time_in_seconds() else ""
            if when == gis.EACH:
                count = len(times[:: self.every.value()])
                files = count * len([n for n in chosen if n != "bed"]) + ("bed" in chosen)
                parts.append(f"{count} outputs, {files} maps")
            elif when == gis.RUN and len(times):
                parts.append(f"{len(times)} outputs, {times[0]:.6g} to {times[-1]:.6g}{unit}")
            else:
                parts.append(f"t = {self.session.scene.time:.6g}{unit}")
        if not crs:
            parts.append(
                "without a coordinate system a GIS does not know where they lie: choose that "
                "of the case's files"
            )
        elif self.place is None:
            parts.append("the case's own coordinates are taken as this system's")
        elif self.place.vertical_datum and {"level", "max_level", "bed"} & set(chosen):
            parts.append(f"heights in {describe(self.place.vertical_datum)}")
        return " · ".join(parts)

    def options(self) -> dict:
        chosen = [n for n, box in self.boxes.items() if box.isChecked()]
        return {
            "folder": str(Path(self.folder.text().strip()).expanduser()),
            "case": self.case_id,
            "source": self.of.currentData(),
            "maps": chosen,
            "when": self.when.currentData(),
            "every": self.every.value(),
            "areas": self.areas.isChecked(),
            "depths": self._depths() if self.areas.isChecked() else [],
            "contours": float(self.contours.value()),
            "places": self.places.isChecked(),
            "shapefiles": self.shapefiles.isChecked(),
            "crs": self.system(),
            "cell": float(self.cell.value()),
            "name": self.name.text().strip(),
        }


def can_export(case) -> bool:
    """Whether a case has an output to make maps of."""
    return case is not None and bool(difference.sources(case))
