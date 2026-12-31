# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""View → Sun and sky: where the light comes from, for the 3D view, films and path tracing.

**Time of day** lets a clock say where the sun is: an hour of a day at a latitude
(:mod:`lagoonviz.core.daytime`), standing still, going on to another hour until the run ends,
or with the run's own seconds. Without it, two sliders: the direction (azimuth, measured from
+x towards +y) and the height above the horizon (elevation). The 3D view follows while they
move. *Look's own* puts the sun back where the look has it. The *Sky* is the weather of the Sea
and Harbour looks: its clouds, how much of the sun comes through, and what the water mirrors.
The dialog stays open beside the window.
"""

from __future__ import annotations

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

from lagoonviz.core import Session
from lagoonviz.core.daytime import LATITUDE, rises, spoken
from lagoonviz.core.looks import DEFAULT_SKY, INDOOR_LOOKS, OWN_SKIES, SKIES, SKY_LOOKS

OWN = "The look's own sun."
INDOORS = "The Wave basin look has the light of its hall: the sun and the sky do not reach it."
YOURS = "Your sun: films and path tracing use it too."
#: how the clock goes on with the run
STILL, UNTIL, REAL = "still", "until", "real"


class SunDialog(QDialog):
    def __init__(self, parent: QWidget, session: Session, look=lambda: None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sun and sky")
        self.session = session
        self.look = look  # the viewport's look now (its own sun)
        self._quiet = False
        form = QFormLayout(self)
        self.clock = QCheckBox("Time of day")
        self.clock.setToolTip(
            "The sun stands where it is at an hour of a day; in the Sea and Harbour looks the "
            "sky, the light and the lamps are those of the hour, from dawn to night"
        )
        self.clock.toggled.connect(lambda _on: self._clock_changed())
        form.addRow(self.clock)
        self.hour, self.hour_row = self._hours("Solar time: at 12:00 the sun is in the south")
        form.addRow("Hour", self.hour_row)
        self.date = QDateEdit(QDate(2026, 6, 21))
        self.date.setDisplayFormat("d MMMM")
        self.date.setToolTip("The day: how high the sun rises and how long the night is")
        self.date.dateChanged.connect(lambda _d: self._clock_changed())
        form.addRow("Day", self.date)
        self.latitude = QDoubleSpinBox()
        self.latitude.setRange(-90.0, 90.0)
        self.latitude.setDecimals(1)
        self.latitude.setSuffix("° N")
        self.latitude.setToolTip(
            "Where the case lies. A georeference (Set-up > Map) knows it, and where north is; "
            "without one north is towards +y"
        )
        self.latitude.valueChanged.connect(lambda _v: self._clock_changed())
        form.addRow("Latitude", self.latitude)
        self.goes = QComboBox()
        self.goes.addItem("Stands still", STILL)
        self.goes.addItem("Goes on until", UNTIL)
        self.goes.addItem("As fast as the run", REAL)
        self.goes.setToolTip(
            "In films and while playing: the hour stays, reaches another one at the end of the "
            "run (a time lapse), or goes with the run's own seconds"
        )
        self.goes.currentIndexChanged.connect(lambda _i: self._clock_changed())
        form.addRow("Clock", self.goes)
        self.until, self.until_row = self._hours("The hour at the end of the run")
        form.addRow("", self.until_row)
        self.clock_rows = [
            w
            for field in (self.hour_row, self.date, self.latitude, self.goes)
            for w in (field, form.labelForField(field))
        ]
        self.azimuth, azimuth_row = self._row(0.0, 360.0, "°", "From +x (0°) towards +y (90°)")
        self.elevation, elevation_row = self._row(
            1.0, 90.0, "°", "Height above the horizon: low for long shadows, 90° overhead"
        )
        form.addRow("Direction", azimuth_row)
        form.addRow("Height", elevation_row)
        self.sun_rows = [
            w for field in (azimuth_row, elevation_row) for w in (field, form.labelForField(field))
        ]
        self.sky = QComboBox()
        for sky in SKIES:
            self.sky.addItem(sky.capitalize(), sky)
        self.sky.setToolTip("The weather: clouds, light and what the water mirrors")
        self.sky.currentIndexChanged.connect(lambda _i: self._sky_changed())
        form.addRow("Sky", self.sky)
        self.sky_label = form.labelForField(self.sky)
        self.note = QLabel()
        self.note.setWordWrap(True)
        form.addRow("", self.note)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.own = QPushButton("Look's own")
        self.own.setToolTip("Put the sun back where the viewport look has it")
        buttons.addButton(self.own, QDialogButtonBox.ResetRole)
        self.own.clicked.connect(self.reset)
        buttons.rejected.connect(self.close)
        form.addRow(buttons)
        self.show_sun()

    def _row(self, low: float, high: float, suffix: str, tip: str):
        slider = QSlider(Qt.Horizontal)
        slider.setRange(round(low * 10), round(high * 10))
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(1)
        spin.setSuffix(suffix)
        spin.setWrapping(high == 360.0)
        for widget in (slider, spin):
            widget.setToolTip(tip)
        slider.valueChanged.connect(lambda v: spin.setValue(v / 10))
        spin.valueChanged.connect(lambda v: slider.setValue(round(v * 10)))
        spin.valueChanged.connect(lambda _v: self._changed())
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(slider, 1)
        row.addWidget(spin)
        holder = QWidget()
        holder.setLayout(row)
        return spin, holder

    def _hours(self, tip: str):
        """A slider over the hours of a day and what it says: (slider, both in a row)."""
        slider, label = QSlider(Qt.Horizontal), QLabel()
        slider.setRange(0, 24 * 12)  # (every five minutes)
        slider.setPageStep(12)
        slider.setToolTip(tip)
        label.setMinimumWidth(label.fontMetrics().horizontalAdvance("00:00 next day"))
        slider.valueChanged.connect(lambda _v: self._clock_changed())
        slider.label = label
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(slider, 1)
        row.addWidget(label)
        holder = QWidget()
        holder.setLayout(row)
        return slider, holder

    def _clock_changed(self) -> None:
        if self._quiet:
            return
        if not self.clock.isChecked():
            self.session.set_time_of_day(None)
            self.show_sun()
            return
        if self.session.scene.clock is None:  # switched on: a fine evening to begin with
            self.session.set_time_of_day(18.0)
            self.show_sun()
            return
        goes, hour, until = self.goes.currentData(), self.hour.value() / 12, self.until.value() / 12
        own = self.session.place_on_earth()[1]
        latitude = self.latitude.value()
        if abs(latitude - round(LATITUDE if own is None else own, 1)) < 0.05:
            latitude = None  # as the case has it
        date = self.date.date()
        self.session.set_time_of_day(
            hour,
            (date.month(), date.day()),
            latitude,
            until=(until if until > hour else until + 24) if goes == UNTIL else None,
            real=goes == REAL,
        )
        self.show_sun()

    def show_sun(self) -> None:
        """The sliders at the session's sun (or the look's), or its clock."""
        clock = self.session.scene.clock
        self._quiet = True
        self.clock.setChecked(clock is not None)
        for widget in self.clock_rows:
            widget.setVisible(clock is not None)
        for widget in self.sun_rows:
            widget.setVisible(clock is None)
        self.until_row.setVisible(clock is not None and clock.until is not None)
        if clock is not None:
            self._show_clock(clock)
        self._quiet = False
        self._show_angles()

    def _show_clock(self, clock) -> None:
        own = self.session.place_on_earth()[1]
        latitude = clock.latitude
        if latitude is None:
            latitude = LATITUDE if own is None else own
        self.hour.setValue(round((clock.hour % 24) * 12))
        self.hour.label.setText(spoken(clock.hour))
        self.date.setDate(QDate(2028, clock.month, clock.day))  # (a year with a 29 February)
        self.latitude.setValue(latitude)
        goes = REAL if clock.real else STILL if clock.until is None else UNTIL
        self.goes.setCurrentIndex(self.goes.findData(goes))
        if clock.until is not None:
            self.until.setValue(round((clock.until % 24) * 12))
            after = " next day" if clock.until >= 24 else ""
            self.until.label.setText(spoken(clock.until) + after)
        now = self.session.hour_of_day()
        up = rises(clock.month, clock.day, latitude)
        height = self.session.sun_angles()[1]
        text = f"At {spoken(now)} the sun is " + (
            f"{height:.0f}° over the horizon."
            if height >= 0
            else f"{-height:.0f}° below the horizon."
        )
        if up is not None:
            text += f" It rises at {spoken(up[0])} and sets at {spoken(up[1])}, solar time."
        elif rises(6 if latitude >= 0 else 12, 21, min(abs(latitude), 60.0)) is not None:
            text += " It does not rise or set on this day."
        self.clock_note = text

    def _show_angles(self) -> None:
        azimuth, elevation = self.session.sun_angles(self.look())
        clock = self.session.scene.clock
        self._quiet = True
        self.azimuth.setValue(azimuth)
        self.elevation.setValue(max(elevation, 1.0))
        self.sky.setCurrentIndex(self.sky.findData(self.session.scene.sky or self._own_sky()))
        for widget in (self.sky, self.sky_label):  # (the other looks have no made sky)
            widget.setVisible(self.look() in SKY_LOOKS)
        for sky in ("evening", "night"):  # the clock says when it is
            self.sky.model().item(self.sky.findData(sky)).setEnabled(clock is None)
        self._quiet = False
        own = self.session.scene.sun is None and clock is None
        self.note.setText(OWN if own else YOURS if clock is None else self.clock_note)
        if self.look() in INDOOR_LOOKS:
            self.note.setText(INDOORS)
        self.own.setEnabled(not own)

    def _own_sky(self) -> str:
        return OWN_SKIES.get(self.look() or "", DEFAULT_SKY)

    def _changed(self) -> None:
        if self._quiet:
            return
        self.session.set_sun(self.azimuth.value() % 360.0, self.elevation.value())
        self.note.setText(YOURS)
        self.own.setEnabled(True)

    def _sky_changed(self) -> None:
        if not self._quiet:
            sky = self.sky.currentData()
            self.session.set_sky(None if sky == self._own_sky() else sky)

    def reset(self) -> None:
        self.session.set_time_of_day(None)
        self.session.set_sun(None, None)
        self.show_sun()
