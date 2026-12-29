# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The CORAL tab of the set-up: REEF3D::CORAL's model of the case (coral.txt) -
a wind turbine on a monopile, floating or on a jacket, a wave energy converter,
moored boats - made from what describes it instead of written line by line
(``lagoonviz.core.coral``).

- *New*: a turbine on a monopile, floating or on a jacket, a wave energy converter
  or moored boats (the other kinds' forms: ``coral_forms.SpecForm`` of
  ``core.coral.forms``), each an example standing in the middle of the domain in
  the case's water; *Import*: a reference turbine from its OpenFAST
  files (the .fst: ElastoDyn's tower and RNA, SubDyn's pile) or its windIO file;
  *Remove*: no coral.txt (and no Z 40).
- The pile and the tower as stations from the bottom up (height, diameter, wall;
  a tower from ElastoDyn as mass per length and stiffness), the foundation, the
  transition piece, the RNA (one rigid body, or from an OpenFAST import its nacelle,
  hub and blades: the rotor parked, idling or operating with its controller in the
  wind), the steel, the wave loads (Morison or
  a slender-body model for steep waves, slamming), the damping, the waves (from the
  REEF3D case, Z 40 1, or CORAL's own) and the time.
- *Estimate*: the masses and the first bending frequencies at once (a beam model);
  *Check with CORAL*: CORAL's static equilibrium and modes of the same model.
- Any other coral.txt (written by hand, or a template's after *Edit as parts*)
  part by part: the tree of its items and a form for each
  (``coral_parts.PartsEditor``); *New › Any structure, part by part* starts from an
  example.

Every change writes coral.txt at once (one undo step); Z 40 1 goes into ctrl.txt
with the other input edits (Save). The structure is drawn in the 3D view with the
set-up (Structures).
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.coral import TITLES, read
from lagoonviz.core.coral import monopile as mp
from lagoonviz.core.coral.forms import FORMS
from lagoonviz.core.coral.forms import get as _get
from lagoonviz.core.coral.forms import put as _set
from lagoonviz.core.coral.parts import Parts
from lagoonviz.gui.panels.coral_forms import SpecForm
from lagoonviz.gui.panels.coral_longterm import LongTermBox
from lagoonviz.gui.panels.coral_parts import PartsEditor
from lagoonviz.gui.panels.setup_actions import run_action

ERROR, WARNING = "#e5484d", "#d9822b"
#: the form's numbers: (box, label, path in the model, unit factor, tip)
FIELDS = [
    ("place", "x (m)", "x", 1.0, "The pile's axis in the REEF3D case"),
    ("place", "y (m)", "y", 1.0, "The pile's axis in the REEF3D case"),
    (
        "place",
        "Water depth (m)",
        "water_depth",
        1.0,
        "From the still water down to the seabed at the pile",
    ),
    ("pile", "Transition piece (t)", "tp_mass", 1000.0, "Mass at the top of the pile"),
    ("rna", "Mass (t)", "rna.mass", 1000.0, "Rotor, hub and nacelle together (the rotor parked)"),
    ("rna", "Centre downwind (m)", "rna.dx", 1.0, "From the tower's axis; negative: upwind"),
    ("rna", "Centre above top (m)", "rna.dz", 1.0, "From the tower's top"),
    ("rna", "Ixx (kg m²)", "rna.Ixx", 1.0, "About the shaft, through the centre of mass"),
    ("rna", "Iyy (kg m²)", "rna.Iyy", 1.0, "Nodding (fore-aft), through the centre of mass"),
    ("rna", "Izz (kg m²)", "rna.Izz", 1.0, "Yaw, through the centre of mass"),
    ("parts", "Nacelle (t)", "rotor.nacelle_mass", 1000.0, "With the yaw bearing"),
    (
        "parts",
        "Nacelle downwind (m)",
        "rotor.nacelle_dx",
        1.0,
        "Its centre of mass from the tower's axis",
    ),
    (
        "parts",
        "Nacelle above top (m)",
        "rotor.nacelle_dz",
        1.0,
        "Its centre of mass above the tower's top",
    ),
    ("parts", "Nacelle inertia (kg m²)", "rotor.nacelle_I", 1.0, "About its centre of mass"),
    ("parts", "Hub (t)", "rotor.hub_mass", 1000.0, "At the rotor's apex"),
    ("parts", "Hub inertia (kg m²)", "rotor.hub_inertia", 1.0, "About the shaft"),
    ("rotor", "Wind at the hub (m/s)", "rotor.wind", 1.0, "Steady, with the shear below"),
    ("rotor", "Shear exponent", "rotor.shear", 1.0, "Power law of the wind over the height"),
    ("rotor", "Rated power (MW)", "rotor.P_rated", 1e6, "Electrical, the generator's output"),
    ("rotor", "Rated speed (rpm)", "rotor.rpm_rated", 1.0, "Of the rotor"),
    ("rotor", "K (N m s²)", "rotor.K", 1.0, "Torque law of region 2 (0: from CORAL's BEM)"),
    ("rotor", "KP (s)", "rotor.KP", 1.0, "Pitch loop's proportional gain (0: tuned by CORAL)"),
    ("rotor", "KI", "rotor.KI", 1.0, "Pitch loop's integral gain (0: tuned by CORAL)"),
    ("rotor", "θK (rad)", "rotor.theta_K", 1.0, "Pitch where the gains halve (1000: no schedule)"),
    (
        "rotor",
        "Blade elements",
        "rotor.blade_elements",
        1.0,
        "Flexible blades of n beams each (0: rigid)",
    ),
    ("steel", "E (GPa)", "steel.E", 1e9, "Young's modulus"),
    ("steel", "G (GPa)", "steel.G", 1e9, "Shear modulus"),
    ("steel", "Density (kg/m³)", "steel.rho", 1.0, "Of the steel"),
    (
        "steel",
        "Outfitting factor",
        "outfitting",
        1.0,
        "Multiplies the tower's steel density (flanges, platforms)",
    ),
    ("loads", "Cd", "loads.Cd", 1.0, "Drag coefficient"),
    ("loads", "Ca", "loads.Ca", 1.0, "Added-mass coefficient (Cm = 1 + Ca)"),
    (
        "loads",
        "Strips per element",
        "loads.strips",
        1.0,
        "Where the loads are integrated along each beam element",
    ),
    (
        "loads",
        "Slamming period (s)",
        "loads.slam_period",
        1.0,
        "The wave period of the breaking crest's celerity",
    ),
    ("run", "Wave height H / Hs (m)", "waves.H", 1.0, "CORAL's own waves"),
    ("run", "Period T / Tp (s)", "waves.T", 1.0, "CORAL's own waves"),
    (
        "run",
        "Damping (% at f1)",
        "damping",
        1.0,
        "Structural damping ratio of the first fore-aft mode",
    ),
    ("run", "Time step (s)", "dt", 1.0, "CORAL's step (several per REEF3D step)"),
    ("run", "End (s)", "end", 1.0, "Of the run (REEF3D's N 41)"),
    ("run", "Output every (s)", "output_dt", 1.0, "The channels written to <name>.dat"),
    ("run", "Element length (m)", "element", 1.0, "The beam elements' length at most"),
]
#: foundation parameters: kind -> (label, path, factor, tip)
SOIL_FIELDS = {
    "linear": [("kh (MN/m²)", "foundation.kh", 1e6, "Lateral spring per metre of pile")],
    "sand": [
        ("Friction angle (°)", "foundation.phi", 1.0, "phi"),
        ("k (MN/m³)", "foundation.k", 1e6, "Initial modulus of subgrade reaction"),
        ("γ' (kN/m³)", "foundation.gamma", 1e3, "Submerged unit weight"),
    ],
    "clay": [
        ("su top (kPa)", "foundation.su", 1e3, "Undrained shear strength at the seabed"),
        ("su toe (kPa)", "foundation.su_bottom", 1e3, "Undrained shear strength at the pile's toe"),
        ("ε50", "foundation.eps50", 1.0, "Strain at half the strength"),
        ("γ' (kN/m³)", "foundation.gamma", 1e3, "Submerged unit weight"),
    ],
    "clamped": [],
}
FILTER = (
    "Turbines and boats (*.fst *.dat *.yaml *.yml *.csv);;OpenFAST (*.fst *.dat);;"
    "windIO (*.yaml *.yml);;Boats in their berths (berths.csv hulls.csv)"
)
#: the kinds in the New menu, in this order
ORDER = ("monopile", "floating", "jacket", "wec", "boats", "parts")


def _number(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1e6 or abs(value) < 1e-3:
        return f"{value:.4g}"
    return f"{value:.6g}"


class CoralTab(QWidget):
    """The CORAL tab of the set-up panel (module doc)."""

    #: a message for the panel's status line: (text, error)
    message = Signal(str, bool)

    def __init__(self, panel, parent=None) -> None:
        super().__init__(parent)
        self.panel = panel
        self.session = panel.session
        self.model: mp.Monopile | None = None
        self._check = None
        self._fatigue = None
        self._filling = False
        self._fields: dict[str, QLineEdit] = {}

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.new_button = QPushButton("New")
        self.new_button.setToolTip(
            "A new model in the middle of the domain, in the case's water: a turbine on a "
            "monopile, floating or on a jacket, a wave energy converter, moored boats; replaces "
            "coral.txt (undo puts it back)"
        )
        menu = QMenu(self.new_button)
        for kind in ORDER:
            menu.addAction(TITLES[kind], lambda k=kind: self.new_model(k))
        self.new_button.setMenu(menu)
        self.import_button = QPushButton("Import…")
        self.import_button.setToolTip(
            "A turbine from its OpenFAST files (the .fst: on a monopile with SubDyn, floating with "
            "MoorDyn and HydroDyn's WAMIT files), its windIO file (.yaml), or boats in their "
            "berths (berths.csv with hulls.csv and the hulls' databases)"
        )
        self.import_button.clicked.connect(lambda: self.import_turbine())
        self.check_button = QPushButton("Check with CORAL")
        self.check_button.setToolTip(
            "Run CORAL on the model in still water: its static equilibrium under gravity and "
            "the first modes (bin/CORAL of REEF3D, 'make coral')"
        )
        self.check_button.clicked.connect(self.check)
        self.fatigue_button = QPushButton("Fatigue from a run…")
        self.fatigue_button.setToolTip(
            "The joints' fatigue from a CORAL run of this jacket: hot-spot stresses with the SCFs, "
            "rainflow counting, damage on the S-N curve (the run's output, REEF3D_CORAL/<name>.dat)"
        )
        self.fatigue_button.clicked.connect(lambda: self.fatigue())
        self.parts_button = QPushButton("Edit as parts")
        self.parts_button.setToolTip(
            "The template's coral.txt as its parts, to change anything in it item by item "
            "(one way: the template's form is gone afterwards; undo goes back)"
        )
        self.parts_button.clicked.connect(self.as_parts)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("No CORAL model: coral.txt removed, Z 40 off")
        self.remove_button.clicked.connect(self.remove)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        for button in (
            self.new_button,
            self.import_button,
            self.check_button,
            self.fatigue_button,
            self.parts_button,
            self.remove_button,
        ):
            row.addWidget(button)
        row.addStretch(1)

        self.boxes = {
            "place": QGroupBox("Position and water"),
            "pile": QGroupBox("Pile and foundation"),
            "tower": QGroupBox("Tower"),
            "rna": QGroupBox("Rotor-nacelle assembly"),
            "rotor": QGroupBox("Rotor, controller and wind"),
            "steel": QGroupBox("Steel"),
            "loads": QGroupBox("Wave loads"),
            "run": QGroupBox("Waves, damping and time"),
            "result": QGroupBox("Estimate and check"),
        }
        self.forms = {name: QFormLayout(box) for name, box in self.boxes.items() if name != "rna"}
        # the RNA: one body as given, or its parts (nacelle, hub, blades) from an import
        self.rna_note = QLabel()
        self.rna_note.setWordWrap(True)
        self.lumped_holder, self.parts_holder = QWidget(), QWidget()
        self.forms["rna"] = QFormLayout(self.lumped_holder)
        self.forms["parts"] = QFormLayout(self.parts_holder)
        for holder in (self.lumped_holder, self.parts_holder):
            holder.layout().setContentsMargins(0, 0, 0, 0)
        rna_column = QVBoxLayout(self.boxes["rna"])
        rna_column.addWidget(self.rna_note)
        rna_column.addWidget(self.lumped_holder)
        rna_column.addWidget(self.parts_holder)
        for name, label, path, factor, tip in FIELDS:
            field = QLineEdit()
            field.setObjectName(f"coral_{path}")
            field.setToolTip(tip)
            field.editingFinished.connect(
                lambda p=path, f=factor, w=field: self._commit_field(p, f, w)
            )
            self._fields[path] = field
            if name == "pile":
                continue  # added after the table
            self.forms[name].addRow(label, field)

        # ---- the pile: its stations, the foundation
        self.pile_table = self._table("pileStations")
        self.pile_table.cellChanged.connect(lambda _r, _c: self._commit_table("pile"))
        self.forms["pile"].addRow(self.pile_table)
        self.forms["pile"].addRow(self._row_buttons("pile"))
        self.forms["pile"].addRow("Transition piece (t)", self._fields["tp_mass"])
        self.foundation_box = QComboBox()
        for key, text in mp.FOUNDATIONS.items():
            self.foundation_box.addItem(text, key)
        self.foundation_box.currentIndexChanged.connect(
            lambda _i: self._commit_choice("foundation.kind", self.foundation_box)
        )
        self.forms["pile"].addRow("Foundation", self.foundation_box)
        self.soil_form = QFormLayout()
        self._soil_fields: dict[str, list[tuple[str, QLineEdit]]] = {}
        holder = QWidget()
        holder.setLayout(self.soil_form)
        self.forms["pile"].addRow(holder)

        # ---- the tower
        self.tower_table = self._table("towerStations")
        self.tower_table.cellChanged.connect(lambda _r, _c: self._commit_table("tower"))
        self.forms["tower"].addRow(self.tower_table)
        self.forms["tower"].addRow(self._row_buttons("tower"))

        # ---- the loads and the waves
        self.load_box = QComboBox()
        for key, text in mp.LOAD_MODELS.items():
            self.load_box.addItem(key, key)
            self.load_box.setItemData(self.load_box.count() - 1, text, Qt.ToolTipRole)
        self.load_box.currentIndexChanged.connect(
            lambda _i: self._commit_choice("loads.model", self.load_box)
        )
        self.forms["loads"].insertRow(0, "Model", self.load_box)
        self.flooded_box = QCheckBox("Water inside the pile moves with it")
        self.flooded_box.toggled.connect(lambda on: self._commit_value("loads.flooded", bool(on)))
        self.forms["loads"].addRow(self.flooded_box)
        self.wall_box = QCheckBox("Buoyancy on the wall (none in the soil)")
        self.wall_box.setToolTip(
            "The water's pressure on the pile's wall, as HydroDyn (CORAL patches 0231 and "
            "0233): the pile stands in the soil, so the water does not lift it, and the water "
            "inside stands on the soil plug. Off: rho g A per metre upwards"
        )
        self.wall_box.toggled.connect(
            lambda on: self._commit_value("loads.wall_pressure", bool(on))
        )
        self.forms["loads"].addRow(self.wall_box)
        self.slam_box = QComboBox()
        for key, text in mp.SLAM_MODELS.items():
            self.slam_box.addItem(text, key)
        self.slam_box.currentIndexChanged.connect(
            lambda _i: self._commit_choice("loads.slam", self.slam_box)
        )
        self.forms["loads"].addRow("Slamming", self.slam_box)
        self.rotor_box = QComboBox()
        for key, text in mp.ROTOR_MODES.items():
            self.rotor_box.addItem(text, key)
        self.rotor_box.currentIndexChanged.connect(
            lambda _i: self._commit_choice("rotor.mode", self.rotor_box)
        )
        self.forms["rotor"].insertRow(0, "Rotor", self.rotor_box)
        self.waves_box = QComboBox()
        for key, text in mp.WAVES.items():
            self.waves_box.addItem(text, key)
        self.waves_box.currentIndexChanged.connect(
            lambda _i: self._commit_choice("waves.kind", self.waves_box)
        )
        self.forms["run"].insertRow(0, "Waves", self.waves_box)

        # ---- the estimate and CORAL's check
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.forms["result"].addRow(self.result)
        self.findings = QLabel()
        self.findings.setWordWrap(True)

        # the long-term fatigue of a turbine from a scatter diagram of sea states
        self.longterm = LongTermBox(self)
        self.longterm.message.connect(self.message.emit)

        # any coral.txt, part by part
        self.parts_editor = PartsEditor()
        self.parts_editor.setObjectName("coral_parts")
        self.parts_editor.changed.connect(self._commit_parts)
        self.parts_editor.refused.connect(lambda text: self.message.emit(text, True))
        self.parts_editor.chosen.connect(self._highlight_part)
        self.parts_editor.read_requested.connect(lambda: self._read_parts(force=True))
        self._choose: int | None = None
        # CORAL's read of the parts: of which lines, how long it took
        self._read_of: tuple | None = None
        self._read_seconds = 0.0

        # the other kinds' forms, made when first shown
        self.kind_forms: dict[str, SpecForm] = {}
        self.kind_holder = QWidget()
        self.kind_column = QVBoxLayout(self.kind_holder)
        self.kind_column.setContentsMargins(0, 0, 0, 0)

        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.findings)
        column.addWidget(self.boxes["result"])
        column.addWidget(self.kind_holder)
        column.addWidget(self.parts_editor)
        column.addWidget(self.longterm)
        for name in ("place", "pile", "tower", "rna", "rotor", "steel", "loads", "run"):
            column.addWidget(self.boxes[name])
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.note)
        layout.addLayout(row)
        layout.addWidget(scroll, 1)

    # ------------------------------------------------------------ widgets
    def _table(self, name: str) -> QTableWidget:
        table = QTableWidget(0, 3)
        table.setObjectName(name)
        table.setHorizontalHeaderLabels(["z (m)", "D (m)", "t (mm)"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.setMinimumHeight(120)
        return table

    def _row_buttons(self, part: str) -> QWidget:
        add, remove = QPushButton("Add station"), QPushButton("Remove station")
        add.setToolTip("A station halfway along the selected piece (or above the top)")
        remove.setToolTip("Remove the selected station")
        add.clicked.connect(lambda: self.add_station(part))
        remove.clicked.connect(lambda: self.remove_station(part))
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch(1)
        return holder

    # ------------------------------------------------------------ the case
    @property
    def case_id(self) -> str:
        return self.panel.case_id

    def refresh(self) -> None:
        """The form from the case's coral.txt."""
        case = self.case_id
        text = None
        if case and case in self.session.scene:
            try:
                text = self.session.coral_text(case)
            except ValueError:
                text = None
        try:
            model = read(text) if text is not None else None
        except (ValueError, KeyError, TypeError):
            model = None
        if model != self.model:
            self._check = None
        self.model = model
        has_case = bool(case)
        self.new_button.setEnabled(has_case)
        self.import_button.setEnabled(has_case)
        self.check_button.setEnabled(model is not None)
        self.remove_button.setEnabled(text is not None)
        self.fatigue_button.setVisible(model is not None and model.kind == "jacket")
        self.parts_button.setVisible(model is not None and model.kind != "parts")
        self.parts_editor.setVisible(model is not None and model.kind == "parts")
        turbine = model is not None and model.kind in ("monopile", "jacket", "floating")
        self.longterm.setVisible(turbine)
        if turbine:
            self.longterm.refresh()
        if model is None or model.kind != "jacket":
            self._fatigue = None
        if not has_case:
            self.note.setText("Open a case to give it a CORAL model.")
        elif text is None:
            self.note.setText(
                "The case has no coral.txt. New or Import makes REEF3D::CORAL's model (Z 40 1): a "
                "wind turbine on a monopile, floating or on a jacket, a wave energy converter, or "
                "boats moored in their berths."
            )
        elif model is None:
            self.note.setText("coral.txt could not be read.")
        elif model.kind == "parts":
            count = sum(1 for item in model.items() if item.words)
            self.note.setText(
                f"coral.txt part by part ({count} items"
                + (f", {model.source}" if model.source else "")
                + "): choose one to change it, or Add. Each change writes it at once (undo goes "
                "back); New or Import replaces it."
            )
        else:
            self.note.setText(
                f"coral.txt of the builder: {TITLES[model.kind].lower()}"
                + (f", from {model.source}" if model.source else "")
                + ". Each change writes it at once (undo goes back)."
            )
        parts = isinstance(model, Parts)
        monopile = isinstance(model, mp.Monopile)
        for name, box in self.boxes.items():
            box.setVisible(model is not None and (monopile or name == "result"))
        self.findings.setVisible(model is not None)
        for kind, form in self.kind_forms.items():
            form.setVisible(model is not None and model.kind == kind)
        if monopile:
            self._fill(model)
        elif parts:
            for form in self.kind_forms.values():
                form.setVisible(False)
            self.parts_editor.fill(model, self._choose)
            self._choose = None
            self._read_parts()
            self._show_result(model)
        elif model is not None:
            form = self._kind_form(model.kind)
            form.setVisible(True)
            form.fill(model)
            self._show_result(model)

    def _kind_form(self, kind: str) -> SpecForm:
        if kind not in self.kind_forms:
            form = SpecForm(FORMS[kind])
            form.setObjectName(f"coral_form_{kind}")
            form.changed.connect(self._commit_value)
            form.refused.connect(lambda text: self.message.emit(text, True))
            self.kind_column.addWidget(form)
            self.kind_forms[kind] = form
        return self.kind_forms[kind]

    def _fill(self, model: mp.Monopile) -> None:
        self._filling = True
        try:
            for _name, _label, path, factor, _tip in FIELDS:
                self._fields[path].setText(_number(_get(model, path) / factor))
            for box, path in (
                (self.foundation_box, "foundation.kind"),
                (self.load_box, "loads.model"),
                (self.slam_box, "loads.slam"),
                (self.waves_box, "waves.kind"),
            ):
                box.setCurrentIndex(max(0, box.findData(_get(model, path))))
            self.flooded_box.setChecked(model.loads.flooded)
            self.wall_box.setChecked(model.loads.wall_pressure)
            self._fill_table(self.pile_table, model.pile)
            self._fill_table(self.tower_table, model.tower)
            self._fill_soil(model)
            own = model.waves.kind in ("regular", "jonswap")
            for path in ("waves.H", "waves.T"):
                self._fields[path].setEnabled(own)
            self._fields["loads.slam_period"].setEnabled(bool(model.loads.slam))
            self._fill_rotor(model)
        finally:
            self._filling = False
        self._show_result(model)

    def _fill_rotor(self, model: mp.Monopile) -> None:
        rotor = model.rotor
        parts = rotor.nacelle_mass > 0
        self.lumped_holder.setVisible(not parts)
        self.parts_holder.setVisible(parts)
        lumped = model.rna_lumped()
        if parts:
            blades = (
                f", {rotor.blades} blades of {rotor.blade_mass / 1000:,.1f} t"
                if rotor.blade_mass
                else ""
            )
            self.rna_note.setText(
                f"Nacelle, hub{blades}: {lumped.mass / 1000:,.1f} t, centre of mass "
                f"{lumped.dx:.2f} m downwind, {lumped.dz:.2f} m above the tower's top (one body "
                "for a parked rotor, the estimate and the check)"
            )
        else:
            self.rna_note.setText(
                "One rigid body (the rotor parked). An import of the turbine's OpenFAST files "
                "gives it its nacelle, hub and blades, the rotor's aerodynamics and controller."
            )
        self.boxes["rotor"].setVisible(rotor.modelled)
        self.rotor_box.setCurrentIndex(max(0, self.rotor_box.findData(rotor.mode)))
        operating = rotor.mode == "operating"
        for path in ("rotor.P_rated", "rotor.rpm_rated", "rotor.K", "rotor.KP", "rotor.KI"):
            self._fields[path].setEnabled(operating)
        self._fields["rotor.theta_K"].setEnabled(operating)
        spinning = rotor.mode != "parked"
        for path in ("rotor.wind", "rotor.shear", "rotor.blade_elements"):
            self._fields[path].setEnabled(spinning)

    def _fill_table(self, table: QTableWidget, stations) -> None:
        tabled = any(s.tabled for s in stations)
        table.blockSignals(True)
        table.setHorizontalHeaderLabels(
            ["z (m)", "m (kg/m)", "EI (N m²)"] if tabled else ["z (m)", "D (m)", "t (mm)"]
        )
        table.setRowCount(len(stations))
        for row, s in enumerate(stations):
            values = (s.z, s.m, s.EI) if tabled else (s.z, s.D, s.t * 1000)
            for col, value in enumerate(values):
                table.setItem(row, col, QTableWidgetItem(_number(value)))
        table.blockSignals(False)
        table.setProperty("tabled", tabled)

    def _fill_soil(self, model: mp.Monopile) -> None:
        while self.soil_form.rowCount():
            self.soil_form.removeRow(0)
        for label, path, factor, tip in SOIL_FIELDS.get(model.foundation.kind, []):
            field = QLineEdit(_number(_get(model, path) / factor))
            field.setToolTip(tip)
            field.setObjectName(f"coral_{path}")
            field.editingFinished.connect(
                lambda p=path, f=factor, w=field: self._commit_field(p, f, w)
            )
            self.soil_form.addRow(label, field)
        if model.foundation.kind != "clamped":
            embedded = QLabel(
                f"Embedded length {model.embedded:.1f} m (the pile's stations below the seabed)"
            )
            embedded.setWordWrap(True)
            self.soil_form.addRow(embedded)

    def _show_result(self, model) -> None:
        from lagoonviz.core.coral.estimate import estimate

        problems = model.check()
        colours = {"error": ERROR, "warning": WARNING, "note": "palette(mid)"}
        shown = problems
        if isinstance(model, Parts):  # the parts' own problems are in the tree too
            shown = [*self._fit(model), *(f for f in problems if f.level != "note")]
            notes = sum(f.level == "note" for f in problems)
            shown = shown[:8] + (
                [type(problems[0])("note", "", f"{notes} lines the catalog does not know")]
                if notes
                else []
            )
            problems = shown
        self.findings.setText(
            "<br>".join(
                f"<span style='color:{colours[f.level]}'>{f.level}: {f.message}</span>"
                for f in shown
            )
        )
        self.findings.setVisible(bool(problems))
        if not isinstance(model, mp.Monopile):
            self.result.setText("<br>".join(self._result_lines(model, None)))
            return
        if any(f.level == "error" for f in problems):
            self.result.setText("The estimate needs a model without errors.")
            return
        found = estimate(model)
        masses = found.masses
        lines = []
        if found.frequencies:
            f1 = found.frequencies[0]
            lines.append(
                "<b>Estimate</b> (beam model): first fore-aft mode "
                f"<b>{f1:.4g} Hz</b> ({1 / f1:.3g} s), second {found.frequencies[1]:.4g} Hz"
                if len(found.frequencies) > 1
                else f"<b>Estimate</b>: first mode <b>{f1:.4g} Hz</b>"
            )
            lines.append(
                f"Damping {model.damping:g} % at f1: CORAL's beta {model.beta(f1):.4g} s "
                f"(stiffness-proportional: {model.damping * found.frequencies[1] / f1:.2g} % at f2)"
                if len(found.frequencies) > 1
                else ""
            )
        lines.append(
            "Masses: "
            + ", ".join(f"{name} {value / 1000:,.0f} t" for name, value in masses.items() if value)
        )
        lines += self._result_lines(model, found)[1:]
        self.result.setText("<br>".join(line for line in lines if line))

    def _result_lines(self, model, found) -> list[str]:
        """The masses and CORAL's check (and, with the estimate, the difference)."""
        lines = [
            "Masses: "
            + ", ".join(
                f"{name} {value / 1000:,.0f} t" for name, value in model.masses().items() if value
            )
            if model.kind != "boats"
            else f"{len(model.boats)} boats, {len(model.ropes)} ropes, "
            f"{model.masses()['boats'] / 1000:,.1f} t"
        ]
        lines += self._fatigue_lines()
        c = self._check
        if c is not None:
            if c.error:
                lines.append(f"<span style='color:{ERROR}'>CORAL: {c.error}</span>")
            else:
                many = 8 if model.kind in ("floating", "boats") else 6
                modes = ", ".join(
                    f"{m.frequency:.4g} Hz ({m.period:.3g} s) {m.direction}" for m in c.modes[:many]
                )
                lines.append(f"<b>CORAL</b>: static equilibrium {c.static}; modes {modes}")
                fa = c.fore_aft()
                if fa and found is not None and found.frequencies:
                    diff = 100 * (fa[0].frequency / found.frequencies[0] - 1)
                    lines.append(f"CORAL's first fore-aft mode is {diff:+.1f} % from the estimate")
        return lines

    # ------------------------------------------------------------ changes
    def _commit(self, model: mp.Monopile, done: str = "") -> bool:
        case = self.case_id
        return run_action(self, lambda: self.session.set_coral_model(model, case=case), done)

    def _edited(self):
        return self.model.copy() if self.model is not None else None

    def _commit_value(self, path: str, value) -> None:
        if self._filling or self.model is None:
            return
        model = self._edited()
        _set(model, path, value)
        if model != self.model:
            self._commit(model)

    def _commit_field(self, path: str, factor: float, field: QLineEdit) -> None:
        if self._filling or self.model is None:
            return
        try:
            value = float(field.text().replace(",", ".")) * factor
        except ValueError:
            self.message.emit(f"{field.text()!r} is not a number", True)
            self.refresh()
            return
        if not math.isfinite(value):
            self.refresh()
            return
        self._commit_value(path, value)

    def _commit_choice(self, path: str, box: QComboBox) -> None:
        self._commit_value(path, box.currentData())

    def _stations(self, table: QTableWidget) -> list[mp.Station] | None:
        tabled = bool(table.property("tabled"))
        stations = []
        for row in range(table.rowCount()):
            try:
                a, b, c = (float(table.item(row, col).text().replace(",", ".")) for col in range(3))
            except (AttributeError, ValueError):
                return None
            stations.append(mp.Station(a, 0.0, 0.0, b, c) if tabled else mp.Station(a, b, c / 1000))
        if tabled:  # keep the drawing's diameters of an imported table
            old = self.model.tower if table is self.tower_table else self.model.pile
            for new, before in zip(stations, old, strict=False):
                new.D = before.D
        return stations

    def _commit_table(self, part: str) -> None:
        if self._filling or self.model is None:
            return
        table = self.pile_table if part == "pile" else self.tower_table
        stations = self._stations(table)
        if stations is None:
            self.message.emit("Each station needs three numbers", True)
            self.refresh()
            return
        self._commit_value(part, stations)

    def add_station(self, part: str) -> None:
        if self.model is None:
            return
        stations = list(getattr(self.model, part))
        table = self.pile_table if part == "pile" else self.tower_table
        row = table.currentRow()
        if 0 <= row < len(stations) - 1:
            a, b = stations[row], stations[row + 1]
            stations.insert(row + 1, mp.interpolate(a, b, 0.5 * (a.z + b.z)))
        elif stations:
            last = stations[-1]
            stations.append(mp.Station(last.z + 10.0, last.D, last.t, last.m, last.EI))
        self._commit_value(part, stations)

    def remove_station(self, part: str) -> None:
        if self.model is None:
            return
        stations = list(getattr(self.model, part))
        table = self.pile_table if part == "pile" else self.tower_table
        row = table.currentRow()
        if not 0 <= row < len(stations) or len(stations) <= 2:
            self.message.emit("Select a station; the pile and the tower keep two at least", True)
            return
        del stations[row]
        self._commit_value(part, stations)

    # ------------------------------------------------------------ actions
    def _fatigue_lines(self) -> list[str]:
        f = self._fatigue
        if f is None:
            return []
        lines = [
            f"<b>Fatigue</b> over {f.seconds:.0f} s of the run ({self.model.fatigue.curve}): "
            "the worst hot spots"
        ]
        for h in f.worst(6):
            lines.append(
                f"{h.joint} {h.side} point {h.point}: damage {h.damage:.3g} "
                f"({h.per_year:.3g} per year of this sea), equivalent range "
                f"{h.equivalent / 1e6:.3g} MPa at 10⁷ cycles, largest {h.largest / 1e6:.3g} MPa"
            )
            j = f.joints.get(h.joint)
            if j is not None:
                s = j.chord if h.side == "chord" else j.brace
                lines.append(
                    f"&nbsp;&nbsp;K {j.K:.0%} X {j.X:.0%} Y {j.Y:.0%}; SCFs axial crown "
                    f"{s.AC:.2f}, saddle {s.AS:.2f}, in-plane {s.MIP:.2f}, out-of-plane "
                    f"{s.MOP:.2f}"
                )
        lines += [f"<span style='color:{WARNING}'>{n}</span>" for n in f.notes[:3]]
        return lines

    def new_turbine(self) -> None:
        self.new_model("monopile")

    def new_model(self, kind: str) -> None:
        if not self.case_id:
            return
        model = self.session.coral_default(self.case_id, kind)
        self._commit(model, f"coral.txt: {TITLES[kind].lower()}; Save writes Z 40 1 into ctrl.txt")

    def import_turbine(self, path: str | None = None) -> None:
        from lagoonviz.core.coral.importers import import_turbine

        if not self.case_id:
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Import a turbine or boats", "", FILTER)
            if not path:
                return
        case = self.case_id
        notes: list[str] = []

        def work():
            base = self.model or self.session.coral_default(case)
            model, found = import_turbine(path, base)
            notes.extend(found)
            notes.extend(self.session.place_coral(model, case))
            self.session.set_coral_model(model, case=case)

        if run_action(self, work):
            self.message.emit("Imported: " + "; ".join(notes), False)

    def check(self) -> None:
        if self.model is None:
            return
        model = self.model
        result = {}

        def work():
            result["check"] = self.session.check_coral(model)

        if run_action(self, work):
            self._check = result["check"]
            self._show_result(model)
            c = self._check
            self.message.emit(c.error or f"CORAL: {len(c.modes)} modes", bool(c.error))

    def fatigue(self, path: str | None = None) -> None:
        """The joints' fatigue from a run's output (asked for when the case has none)."""
        if self.model is None or self.model.kind != "jacket":
            return
        case = self.case_id
        if path is None:
            folder = self.session.data.case_folder(case)
            name = f"{self.model.name}.dat"
            found = [folder / "REEF3D_CORAL" / name, folder / name] if folder else []
            existing = next((p for p in found if p.is_file()), None)
            if existing is None:
                path, _ = QFileDialog.getOpenFileName(
                    self, "CORAL's output of the jacket", str(folder or ""), "CORAL output (*.dat)"
                )
                if not path:
                    return
            else:
                path = str(existing)
        result = {}

        def work():
            result["fatigue"] = self.session.coral_fatigue(path, case=case)

        if run_action(self, work):
            self._fatigue = result["fatigue"]
            self._show_result(self.model)
            worst = self._fatigue.worst(1)
            self.message.emit(
                f"Fatigue: {len(self._fatigue.by_joint())} joints"
                + (f", the worst {worst[0].joint} ({worst[0].side})" if worst else ""),
                False,
            )

    def _commit_parts(self, parts, done: str, choose: int) -> None:
        self._choose = choose
        if not self._commit(parts, done):
            self._choose = None
        self._highlight_part(choose)

    def _read_parts(self, force: bool = False) -> None:
        """CORAL reads the parts (after each change while that takes under 2 s, or
        when asked) and the editor marks the part it does not take."""
        from lagoonviz.core.coral.run import find_coral

        model = self.model
        if not isinstance(model, Parts) or find_coral() is None:
            self.parts_editor.set_coral(None)
            return
        key = (self.case_id, tuple(model.lines))
        if key == self._read_of and not force:
            return
        if not force and self._read_seconds > 2.0:
            self.parts_editor.set_coral(None)
            return
        try:
            read = self.session.read_coral(model, case=self.case_id)
        except ValueError as error:
            self.message.emit(str(error), True)
            return
        self._read_of, self._read_seconds = key, read.seconds
        self.parts_editor.set_coral(read)
        if force:
            self.message.emit(
                "CORAL reads it" if read.ok else f"CORAL: {read.message}", not read.ok
            )

    def select_line(self, number: int) -> bool:
        """The part that starts at (or goes over) a line of coral.txt chosen; False: the
        model is a template's, or there is no part."""
        self.refresh()
        if not isinstance(self.model, Parts):
            return False
        at = [i for i, it in enumerate(self.model.items()) if it.words and it.line <= number]
        if not at:
            return False
        self.parts_editor.choose(at[-1])
        return True

    def _fit(self, model) -> list:
        """How the parts fit the case's ctrl.txt and hulls (a coupled run, Z 40 1)."""
        from lagoonviz.core.coral.in_case import check_fit

        setup = self.session.data.case_setup(self.case_id) if self.case_id else None
        if setup is None or not setup.ctrl or setup.ctrl.int("Z 40", 0) <= 0:
            return []
        setup.refresh()
        return [f for f in check_fit(model, setup) if f.level != "note"]

    def _highlight_part(self, index: int) -> None:
        """The part chosen lights up in the 3D view."""
        from lagoonviz.core.data.setup import CORAL_PART

        if self.case_id:
            code = CORAL_PART if index is not None and index >= 0 else ""
            self.session.data.set_highlight(self.case_id, "coral.txt", code, max(index or 0, 0))

    def as_parts(self) -> None:
        """The template's model as parts (one way; undo goes back)."""
        if self.model is None or self.model.kind == "parts":
            return
        self._commit(Parts.from_model(self.model), "coral.txt: part by part")

    def remove(self) -> None:
        if self.case_id:
            self._commit(None, "coral.txt removed")

    def highlight(self) -> None:
        """The structure lights up in the 3D view."""
        if self.case_id:
            self.session.data.set_highlight(self.case_id, "coral.txt", "", 0)
