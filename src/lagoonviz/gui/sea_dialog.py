# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""View → Sea, Harbour and Wave basin looks: what these looks draw besides the
results, for the 3D view and films.

The background ocean, the spray, grass, land beyond the domain, trees, houses and film tones on or
off, and sliders for how strong the short waves on the water and the spray are; what the
floating bodies' ships are drawn as, and quays with a terminal, clicked in the 2D view. The
3D view follows at once. The dialog stays open beside the window. In the other looks its
settings are grey, with buttons to these two.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import Session
from lagoonviz.core.kinds import KINDS
from lagoonviz.core.looks import (
    INDOOR_LOOKS,
    SEA_CHOICES,
    SEA_GROUPS,
    SEA_MOST,
    SEA_OPTIONS,
    SEA_SCALES,
    SEA_UNITS,
    WATER_LOOKS,
    options_of,
    sea_options,
)


class SeaDialog(QDialog):
    #: a quay's edge is to be clicked in the 2D view
    drawLine = Signal()

    def __init__(self, parent: QWidget, session: Session, look, choose) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sea, Harbour and Wave basin looks")
        self.session = session
        self.look = look  # the viewport's look now
        self._quiet = False
        box = QVBoxLayout(self)
        self.other = QWidget()
        row = QHBoxLayout(self.other)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("The view has another look now."), 1)
        self.choose = {}
        for name, label in WATER_LOOKS.items():
            button = self.choose[name] = QPushButton(f"Use the {label} look")
            button.clicked.connect(lambda _on=False, n=name: choose(n))
            row.addWidget(button)
        box.addWidget(self.other)
        self.settings = QWidget()
        inner = QVBoxLayout(self.settings)
        inner.setContentsMargins(0, 0, 0, 0)
        self.boxes: dict[str, QCheckBox] = {}
        self.amounts: dict[str, QSpinBox] = {}
        self.sliders: dict[str, QSlider] = {}
        self.choices: dict[str, QComboBox] = {}
        #: what belongs to an option, and the groups of them: some looks do not have them
        self.rows: dict[str, tuple[QWidget, ...]] = {}
        self.groups: dict[str, QGroupBox] = {}
        columns = QHBoxLayout()
        sides = [QVBoxLayout(), QVBoxLayout()]
        for title, names in SEA_GROUPS.items():
            group = self.groups[title] = QGroupBox(title)
            column = QVBoxLayout(group)
            rows = QGridLayout()
            rows.setColumnStretch(1, 1)
            for name in names:
                label, tip, own = SEA_OPTIONS[name]
                if name in SEA_CHOICES:
                    self._choice(rows, name, label, tip)
                elif isinstance(own, bool):
                    check = self.boxes[name] = QCheckBox(label)
                    check.setToolTip(tip)
                    check.toggled.connect(lambda on, n=name: self._changed(n, on))
                    column.addWidget(check)
                    self.rows[name] = (check,)
                else:
                    self._amount(rows, name, label, tip)
            column.addLayout(rows)
            if "real" in names:
                self.report = QLabel()
                self.report.setWordWrap(True)
                self.report.setEnabled(False)
                self.report.hide()
                column.addWidget(self.report)
            sides[0 if title in ("Water", "Results", "Picture") else 1].addWidget(group)
        for side in sides:
            side.addStretch(1)
            columns.addLayout(side, 1)
        inner.addLayout(columns)
        self._ships_and_quays(inner)
        box.addWidget(self.settings)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.own = QPushButton("Defaults")
        self.own.setToolTip("All of these as the look has them by itself; ships and quays stay")
        buttons.addButton(self.own, QDialogButtonBox.ResetRole)
        self.own.clicked.connect(lambda _on=False: self.session.scene.set_sea_look({}))
        buttons.rejected.connect(self.close)
        box.addWidget(buttons)
        self.show_options()

    def _ships_and_quays(self, box: QVBoxLayout) -> None:
        row = QHBoxLayout()
        self.ships_label = QLabel("Bodies drawn as")
        row.addWidget(self.ships_label)
        self.ships = QComboBox()
        spec = KINDS["body"].properties["ship"]
        for kind in spec.choices:
            self.ships.addItem(kind.capitalize(), kind)
        self.ships.setToolTip(spec.tip + ". Each item has its own in Properties")
        self.ships.currentIndexChanged.connect(lambda _i: self._ships_changed())
        row.addWidget(self.ships, 1)
        box.addLayout(row)
        self.quayside = QWidget()  # (there is none in a hall)
        box.addWidget(self.quayside)
        box = QVBoxLayout(self.quayside)
        box.setContentsMargins(0, 0, 0, 0)
        self.quays = QListWidget()
        self.quays.setMaximumHeight(72)
        box.addWidget(QLabel("Quays with a container terminal"))
        box.addWidget(self.quays)
        row = QHBoxLayout()
        self.draw = QPushButton("Draw a quay...")
        self.draw.setToolTip(
            "Click the quay's edge in the 2D view from the top; click the last point again to "
            "end. The terminal stands on the land behind it. Drawn only: REEF3D does not know it"
        )
        self.draw.clicked.connect(lambda _on=False: self.drawLine.emit())
        self.deep = QSpinBox()
        self.deep.setRange(10, 1500)
        self.deep.setSingleStep(10)
        self.deep.setValue(150)
        self.deep.setSuffix(" m deep")
        self.deep.setToolTip("How far the next quay's terminal goes back from the edge")
        self.remove = QPushButton("Remove")
        self.remove.clicked.connect(lambda _on=False: self._remove())
        for widget in (self.draw, self.deep, self.remove):
            row.addWidget(widget)
        box.addLayout(row)

    def _bodies(self) -> list:
        return [item for item in self.session.scene if item.kind == "body"]

    def _ships_changed(self) -> None:
        if not self._quiet:
            for item in self._bodies():
                self.session.set_property(item.id, "ship", self.ships.currentData())

    def _remove(self) -> None:
        if self.session.scene.quays:
            self.session.remove_quay(self.quays.currentRow())

    def _choice(self, rows: QGridLayout, name: str, label: str, tip: str) -> None:
        box = self.choices[name] = QComboBox()
        for value in SEA_CHOICES[name]:
            box.addItem(value.capitalize(), value)
        box.setToolTip(tip)
        box.currentIndexChanged.connect(lambda _i: self._changed(name, box.currentData()))
        row = rows.rowCount()
        words = QLabel(label)
        rows.addWidget(words, row, 0)
        rows.addWidget(box, row, 1, 1, 2)
        self.rows[name] = (words, box)

    def _amount(self, rows: QGridLayout, name: str, label: str, tip: str) -> None:
        unit, step = SEA_UNITS.get(name, ("%", 10.0))
        share = SEA_SCALES[unit]  # what the box shows of the value
        most = round(share * SEA_MOST[name])
        slider = self.sliders[name] = QSlider(Qt.Horizontal)
        slider.setRange(0, most)
        slider.setMinimumWidth(160)
        spin = self.amounts[name] = QSpinBox()
        spin.setRange(0, most)
        spin.setSingleStep(round(step))
        spin.setSuffix(f" {unit}")
        for widget in (slider, spin):
            widget.setToolTip(tip)
        if unit != "%":  # takes a while: when the slider is let go, when the number is typed
            slider.setSingleStep(round(step))
            slider.setPageStep(4 * round(step))
            slider.setTracking(False)
            spin.setKeyboardTracking(False)
            slider.sliderMoved.connect(lambda v: spin.lineEdit().setText(f"{v}{spin.suffix()}"))
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)
        spin.valueChanged.connect(lambda v: self._changed(name, v / share))
        row = rows.rowCount()
        self.rows[name] = (QLabel(label), slider, spin)
        for column, widget in enumerate(self.rows[name]):
            rows.addWidget(widget, row, column)

    def show_report(self, text: str) -> None:
        """What came of asking for map data."""
        self.report.setText(text)
        self.report.setVisible(bool(text) and self.boxes["real"].isChecked())

    def on_scene(self, event: str, _item: str = "") -> None:
        if event in ("sea_look", "reset", "added", "removed", "changed"):
            self.show_options()

    def show_options(self) -> None:
        """The settings as the session has them."""
        look, scene = self.look(), self.session.scene
        options = sea_options(scene.sea_look, look)
        self._quiet = True
        bodies = self._bodies()
        kind = bodies[0].properties.get("ship", "as computed") if bodies else "as computed"
        self.ships.setCurrentIndex(self.ships.findData(kind))
        for widget in (self.ships, self.ships_label):
            widget.setEnabled(bool(bodies))
        chosen = self.quays.currentRow()
        self.quays.clear()
        for q in scene.quays:
            (ax, ay), (bx, by) = q["start"], q["end"]
            self.quays.addItem(f"({ax:.0f}, {ay:.0f}) to ({bx:.0f}, {by:.0f}), {q['deep']:.0f} m")
        self.quays.setCurrentRow(chosen if 0 <= chosen < len(scene.quays) else len(scene.quays) - 1)
        self.remove.setEnabled(bool(scene.quays))
        for name, check in self.boxes.items():
            check.setChecked(options[name])
        for name, box in self.choices.items():
            box.setCurrentIndex(box.findData(options[name]))
        for name, spin in self.amounts.items():
            spin.setValue(round(options[name] * SEA_SCALES[SEA_UNITS.get(name, ("%",))[0]]))
        for widget in (self.amounts["spray_strength"], self.sliders["spray_strength"]):
            widget.setEnabled(options["spray"])
        for widget in (self.amounts["mountains"], self.sliders["mountains"]):
            widget.setEnabled(not options["real"])  # the map has the real ones
        self.boxes["skerries"].setEnabled(bool(options["ocean"]) and not options["real"])
        self._quiet = False
        self.show_report(self.report.text())
        sea = look in WATER_LOOKS
        there = options_of(look if sea else None)
        for name, widgets in self.rows.items():
            for widget in widgets:
                widget.setVisible(name in there)
        for title, group in self.groups.items():
            group.setVisible(any(name in there for name in SEA_GROUPS[title]))
        self.quayside.setVisible(look not in INDOOR_LOOKS)
        self.settings.setEnabled(sea)
        self.other.setVisible(not sea)
        self.own.setEnabled(sea and bool(scene.sea_look))

    def _changed(self, name: str, value) -> None:
        if not self._quiet:
            look = self.look()
            self.session.set_sea_look(**{name: value}, look=look if look in WATER_LOOKS else None)
