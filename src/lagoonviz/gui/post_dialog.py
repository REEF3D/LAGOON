# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Run mode › *Post-processing…*: what is made of every run when it is done, and how
(:class:`lagoonviz.core.nwt.Recipe`): wave spectra, reflection, spurious waves; discharge,
water balance, flooded land and GIS maps; and pictures of the 3D view at the times given.
What is left empty is worked out from the case's ctrl.txt."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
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
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.flood import lines_of
from lagoonviz.core.nwt import Recipe
from lagoonviz.gui.theme import COLORS

VIEWS = (
    ("Automatic (a 2D flume from its side)", "auto"),
    ("Perspective", "perspective"),
    ("Top", "top"),
    ("Side (looking along y)", "right"),
    ("2D from the top", "2d"),
    ("2D from the side", "2d-right"),
)
WAVES = (("As in ctrl.txt (B 92)", "auto"), ("Regular", "regular"), ("Irregular", "irregular"))
SIZES = ("1600x900", "1920x1080", "2560x1440", "3840x2160", "1600x600")
FIGURES = ("png", "pdf", "svg")
FLOODS = (("In runs without waves", "auto"), ("Always", "yes"), ("Never", "no"))
#: which discharge lines: each run's own, those the settings have, those of another case
OWN, KEPT, OTHER = "own", "kept", "other"


def _number(text: str, name: str) -> float | None:
    """A field's number; None when it is empty."""
    text = text.strip().replace(",", ".")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{name}: {text} is no number") from None


class PostDialog(QDialog):
    """The settings of the post-processing; :meth:`recipe` reads them. ``cases``: the runs
    there are, (name, folder), whose discharge lines can be taken for all."""

    def __init__(
        self,
        recipe: Recipe,
        after: bool,
        parent: QWidget | None = None,
        cases: list[tuple[str, str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Post-processing")
        self._recipe = recipe

        self.after = QCheckBox("After every run, when it is done")
        self.after.setChecked(after)

        def edit(value, tip: str, placeholder: str = "worked out") -> QLineEdit:
            field = QLineEdit("" if value in (None, 0, 0.0, "") else f"{value}")
            field.setPlaceholderText(placeholder)
            field.setToolTip(tip)
            return field

        self.spectra = QCheckBox("Wave spectra (Hm0, Tp, H1/3 ... of every gauge)")
        self.reflection = QCheckBox("Reflection (incident and reflected waves, Kr)")
        self.spurious = QCheckBox("Spurious waves (free harmonics, free long waves)")
        for box, on in (
            (self.spectra, recipe.spectra),
            (self.reflection, recipe.reflection),
            (self.spurious, recipe.spurious),
        ):
            box.setChecked(on)
        self.start = edit(recipe.start, "Start of the time window [s]")
        self.end = edit(recipe.end, "End of the time window [s]")
        self.gauges = edit(
            ", ".join(recipe.gauges),
            "Gauges for the reflection and the spurious waves, e.g. P1, P2, P3. Empty: "
            "those between the generation zone and the beach, in front of a body, structure "
            "or slope of the case",
            "those in front of a structure",
        )
        self.depth = edit(recipe.depth, "Water depth at the gauges [m]", "from ctrl.txt")
        self.waves = QComboBox()
        for text, key in WAVES:
            self.waves.addItem(text, key)
        self.waves.setCurrentIndex(max(self.waves.findData(recipe.waves), 0))
        window = QHBoxLayout()
        window.addWidget(self.start)
        window.addWidget(QLabel("to"))
        window.addWidget(self.end)
        window.addWidget(QLabel("s"))
        form = QFormLayout()
        form.addRow("Time window", window)
        form.addRow("Gauges", self.gauges)
        form.addRow("Water depth [m]", self.depth)
        form.addRow("Waves", self.waves)
        tank = QWidget()
        layout = QVBoxLayout(tank)
        for box in (self.spectra, self.reflection, self.spurious):
            layout.addWidget(box)
        layout.addLayout(form)
        layout.addStretch(1)
        water = self._water_page(recipe, edit, cases or [])

        self.pictures = QGroupBox("Pictures of the 3D view")
        self.pictures.setCheckable(True)
        self.pictures.setChecked(bool(recipe.times))
        self.times = QLineEdit(", ".join(str(t) for t in recipe.times) or "end")
        self.times.setToolTip(
            "Times to show [s], comma separated; end: the last output; 10:20:0.5: from 10 to "
            "20 s every 0.5 s"
        )
        self.view = QComboBox()
        for text, key in VIEWS:
            self.view.addItem(text, key)
        if self.view.findData(recipe.view) < 0:
            self.view.addItem(recipe.view, recipe.view)
        self.view.setCurrentIndex(self.view.findData(recipe.view))
        self.size = QComboBox()
        self.size.setEditable(True)
        self.size.addItems(SIZES)
        self.size.setCurrentText(recipe.size)
        self.session = edit(
            recipe.session,
            "Every case shown as this saved session shows its case: items, colours, camera "
            "(File › Save session)",
            "LAGOON's own look",
        )
        choose = QPushButton("Choose…")
        choose.clicked.connect(self._choose)
        look = QHBoxLayout()
        look.addWidget(self.session, 1)
        look.addWidget(choose)
        form = QFormLayout(self.pictures)
        form.addRow("Times [s]", self.times)
        form.addRow("View", self.view)
        form.addRow("Size", self.size)
        form.addRow("As in the session", look)

        self.figures = QComboBox()
        self.figures.addItems(FIGURES)
        self.figures.setCurrentText(recipe.figures)
        kind = QFormLayout()
        kind.addRow("Figures as", self.figures)

        self.error = QLabel()
        self.error.setObjectName("postError")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #c0392b;")
        self.error.setVisible(False)
        note = QLabel(
            "Numbers, figures and pictures go into the case's LAGOON_Post folder. The same from "
            "a terminal, for any number of cases: lagoon-post."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {COLORS['dim']};")
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._keep)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.tabs.addTab(tank, "Wave tank")
        self.tabs.addTab(water, "Discharge and flood")
        layout.addWidget(self.after)
        layout.addWidget(self.tabs)
        layout.addWidget(self.pictures)
        layout.addLayout(kind)
        layout.addWidget(note)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self.setMinimumWidth(520)

    def _water_page(self, recipe: Recipe, edit, cases) -> QWidget:
        self.lines = QCheckBox("Discharge through lines, water balance of areas")
        self.lines.setChecked(recipe.lines)
        self.lines_of = QComboBox()
        self.lines_of.setObjectName("postLines")
        self.lines_of.setToolTip(
            "Draw them in the 3D view of one run (Discharge in the view's bar, Add › Water "
            "balance of an area…), and take them for all runs of a series"
        )
        self.lines_of.addItem("Those placed in each run itself", OWN)
        if recipe.flows:
            names = ", ".join(str(f.get("name", "")) for f in recipe.flows)
            self.lines_of.addItem(f"The same for all: {names}", KEPT)
        for name, folder in cases:
            if folder and (count := len(lines_of(folder))):
                self.lines_of.addItem(f"The {count} of {name}, for all", folder)
        self.lines_of.addItem("Those of another case, for all…", OTHER)
        self.lines_of.setCurrentIndex(1 if recipe.flows else 0)
        self.lines_of.activated.connect(self._lines_chosen)
        self.balance = QCheckBox("Water balance of the whole domain")
        self.balance.setChecked(recipe.balance)
        self.flood = QComboBox()
        for text, key in FLOODS:
            self.flood.addItem(text, key)
        self.flood.setCurrentIndex(max(self.flood.findData(recipe.flood), 0))
        self.flood.setToolTip(
            "The land that was dry at the first output and under water later: its area, the "
            "greatest depth and the highest speed on it, a map"
        )
        self.gis = QGroupBox("GIS maps of the whole run (GeoTIFF, GeoPackage)")
        self.gis.setCheckable(True)
        self.gis.setChecked(recipe.gis)
        self.crs = edit(
            recipe.crs, "Coordinate system of the maps, e.g. EPSG:25832", "that of each case"
        )
        self.cell = edit(recipe.cell, "Size of a pixel [m]", "the grid's")
        self.depths = edit(
            ", ".join(f"{d:g}" for d in recipe.depths),
            "Depths [m] the area under water is divided at, e.g. 0.5, 1, 2",
            "undivided",
        )
        maps = QFormLayout(self.gis)
        maps.addRow("Coordinate system", self.crs)
        maps.addRow("Pixel [m]", self.cell)
        maps.addRow("Areas by depth [m]", self.depths)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("Lines and areas", self.lines_of)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.lines)
        layout.addLayout(form)
        layout.addWidget(self.balance)
        form = QFormLayout()
        form.addRow("Flooded land", self.flood)
        layout.addLayout(form)
        layout.addWidget(self.gis)
        layout.addStretch(1)
        self.lines.toggled.connect(self.lines_of.setEnabled)
        self.lines_of.setEnabled(recipe.lines)
        return page

    def _lines_chosen(self, index: int) -> None:
        if self.lines_of.itemData(index) != OTHER:
            return
        folder = QFileDialog.getExistingDirectory(
            self, "The case whose lines are taken", str(Path.home())
        )
        self.take_lines(folder)

    def take_lines(self, folder: str) -> bool:
        """The lines of the case in ``folder`` for all runs."""
        count = len(lines_of(folder)) if folder else 0
        if not count:
            self.lines_of.setCurrentIndex(0)
            if folder:
                self._say(f"{Path(folder).name} has no discharge lines or balanced areas")
            return False
        self.error.setVisible(False)
        at = self.lines_of.findData(folder)
        if at < 0:
            at = self.lines_of.count() - 1
            self.lines_of.insertItem(at, f"The {count} of {Path(folder).name}, for all", folder)
        self.lines_of.setCurrentIndex(at)
        return True

    def _flows(self) -> list[dict]:
        chosen = self.lines_of.currentData()
        if chosen in (OWN, OTHER):
            return []
        return self._recipe.flows if chosen == KEPT else lines_of(chosen)

    def _choose(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "A saved session", str(Path.home()), "LAGOON sessions (*.lagoon-session)"
        )
        if path:
            self.session.setText(path)

    def recipe(self) -> Recipe:
        """The settings as they are in the dialog; ``ValueError`` says what is wrong."""
        times: list = []
        if self.pictures.isChecked():
            times = [t.strip() for t in self.times.text().split(",") if t.strip()]
            for entry in times:
                parts = entry.split(":")
                if len(parts) not in (1, 3):
                    raise ValueError(f"Times: {entry} is not a time, end or from:to:step")
                for part in parts:
                    if part.strip().lower() != "end":
                        _number(part, "Times")
            if not times:
                raise ValueError("Times: give a time, or switch the pictures off")
        width, _, height = self.size.currentText().lower().partition("x")
        if not (width.strip().isdigit() and height.strip().isdigit()):
            raise ValueError(f"Size: {self.size.currentText()} is not like 1600x900")
        values = self._recipe.to_dict()
        values.update(
            spectra=self.spectra.isChecked(),
            reflection=self.reflection.isChecked(),
            spurious=self.spurious.isChecked(),
            times=times,
            gauges=[g.strip() for g in self.gauges.text().split(",") if g.strip()],
            depth=_number(self.depth.text(), "Water depth") or 0.0,
            waves=self.waves.currentData(),
            view=self.view.currentData(),
            size=f"{int(width)}x{int(height)}",
            session=self.session.text().strip(),
            figures=self.figures.currentText(),
            lines=self.lines.isChecked(),
            flows=self._flows(),
            balance=self.balance.isChecked(),
            flood=self.flood.currentData(),
            gis=self.gis.isChecked(),
            crs=self.crs.text().strip(),
            cell=_number(self.cell.text(), "Pixel") or 0.0,
            depths=[
                _number(d, "Areas by depth")
                for d in self.depths.text().replace(";", ",").split(",")
                if d.strip()
            ],
        )
        recipe = Recipe.from_dict(values)
        recipe.start = _number(self.start.text(), "Time window")
        recipe.end = _number(self.end.text(), "Time window")
        if recipe.start is not None and recipe.end is not None and recipe.end <= recipe.start:
            raise ValueError("Time window: its end is before its start")
        if recipe.session and not Path(recipe.session).expanduser().is_file():
            raise ValueError(f"no session {recipe.session}")
        return recipe.check()

    def _keep(self) -> None:
        try:
            self.recipe()
        except ValueError as error:
            self._say(str(error))
            return
        self.accept()

    def _say(self, what: str) -> None:
        self.error.setText(what)
        self.error.setVisible(True)


__all__ = ["PostDialog"]
