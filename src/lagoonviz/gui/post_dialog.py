# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Run mode › *Post-processing…*: what is made of every run when it is done, and how
(:class:`lagoonviz.core.nwt.Recipe`): wave spectra, reflection, spurious waves, and
pictures of the 3D view at the times given. What is left empty is worked out from the
case's ctrl.txt."""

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
    QVBoxLayout,
    QWidget,
)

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
    """The settings of the post-processing; :meth:`recipe` reads them."""

    def __init__(self, recipe: Recipe, after: bool, parent: QWidget | None = None) -> None:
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
        tank = QGroupBox("Wave tank")
        layout = QVBoxLayout(tank)
        for box in (self.spectra, self.reflection, self.spurious):
            layout.addWidget(box)
        layout.addLayout(form)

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
        layout.addWidget(self.after)
        layout.addWidget(tank)
        layout.addWidget(self.pictures)
        layout.addLayout(kind)
        layout.addWidget(note)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self.setMinimumWidth(520)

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
            self.error.setText(str(error))
            self.error.setVisible(True)
            return
        self.accept()


__all__ = ["PostDialog"]
