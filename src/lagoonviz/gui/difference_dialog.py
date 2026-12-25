# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Add → Difference: which run minus which, of what, at each time or over the whole run."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.difference import OVER, sources

#: the last choice of the two cases
OPEN = "open"


class DifferenceDialog(QDialog):
    """The two cases, the output, the time; :meth:`options` as ``session.add_difference``
    takes them."""

    #: another case is to be opened, for the run (0) or the reference (1)
    openWanted = Signal(int)

    def __init__(self, session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self.setObjectName("differenceDialog")
        self.setWindowTitle("Difference of two runs")
        self.setMinimumWidth(460)
        self.cases = (QComboBox(), QComboBox())
        self.cases[0].setObjectName("differenceRun")
        self.cases[1].setObjectName("differenceReference")
        swap = QPushButton("Swap")
        swap.setObjectName("differenceSwap")
        swap.setAutoDefault(False)
        swap.clicked.connect(self.swap)
        self.source = QComboBox()
        self.source.setObjectName("differenceSource")
        self.over = QComboBox()
        self.over.setObjectName("differenceOver")
        self.over.addItem("at the time shown", OVER[0])
        self.over.addItem("over the whole run: highest depths, wave heights, ...", OVER[1])
        self.start, self.end, self.shift = (QDoubleSpinBox() for _ in range(3))
        for box in (self.start, self.end, self.shift):
            box.setDecimals(3)
            box.setRange(-1e9 if box is self.shift else 0.0, 1e9)
            box.setSuffix(" s")
        self.end.setSpecialValueText("as far as both go")
        self.shift.setToolTip(
            "Added to the reference's times, when its waves or flood start at another time"
        )
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setEnabled(False)
        window = QHBoxLayout()
        window.addWidget(self.start, 1)
        window.addWidget(QLabel("to"))
        window.addWidget(self.end, 1)
        first = QHBoxLayout()
        first.addWidget(self.cases[0], 1)
        first.addWidget(swap)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.form.addRow("Run", first)
        self.form.addRow("minus", self.cases[1])
        self.form.addRow("Of", self.source)
        self.form.addRow("When", self.over)
        self.form.addRow("From", window)
        self.form.addRow("Reference later by", self.shift)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Show the difference")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(self.form)
        layout.addWidget(self.note)
        layout.addWidget(self.buttons)
        self.fill()
        for k, box in enumerate(self.cases):
            box.currentIndexChanged.connect(lambda _i, k=k: self._case_chosen(k))
        self.over.currentIndexChanged.connect(lambda _i: self._tell())
        self.source.currentIndexChanged.connect(lambda _i: self._tell())

    # ------------------------------------------------------------- the cases
    def fill(self, run: str = "", reference: str = "") -> None:
        """The cases open now: the last opened minus the first, unless named."""
        known = [i for i in self.session.scene if i.kind == "case"]
        ids = [i.id for i in known]
        reference = reference or next((c for c in ids if c != run), "")
        run = run or next((c for c in reversed(ids) if c != reference), "")
        for box, chosen in zip(self.cases, (run, reference), strict=True):
            box.blockSignals(True)
            box.clear()
            for item in known:
                box.addItem(item.name, item.id)
            box.addItem("Open a case…", OPEN)
            box.setCurrentIndex(box.findData(chosen) if chosen in ids else -1)
            box.blockSignals(False)
        self._sources()

    def swap(self) -> None:
        run, reference = (box.currentData() for box in self.cases)
        if run and reference:
            self.fill(reference, run)

    def _case_chosen(self, which: int) -> None:
        if self.cases[which].currentData() == OPEN:
            self.cases[which].setCurrentIndex(-1)
            self.openWanted.emit(which)
            return
        self._sources()

    def opened(self, which: int, case_id: str) -> None:
        """A case opened from here."""
        chosen = [box.currentData() or "" for box in self.cases]
        chosen[which] = case_id
        self.fill(*chosen)

    def _sources(self) -> None:
        self.source.blockSignals(True)
        self.source.clear()
        run = self.cases[0].currentData()
        for dataset in sources(self.session.data.case(run)) if run and run != OPEN else []:
            self.source.addItem(dataset.label, dataset.key)
        self.source.blockSignals(False)
        self._tell()

    def _tell(self) -> None:
        """What is compared, or what is missing."""
        whole = self.over.currentData() == OVER[1]
        self.form.setRowVisible(4, whole)
        run, reference = (box.currentData() for box in self.cases)
        ok = self.buttons.button(QDialogButtonBox.Ok)
        text, fine = "", False
        if not run or not reference:
            text = "Two cases: choose or open the one that is missing"
        elif run == reference:
            text = "The run and the reference are the same case"
        elif not self.source.count():
            text = "The run has no surface to compare"
        else:
            data = self.session.data
            try:
                pair = data.difference_pair(data.scene.get(run), self.options())
                fine = True
                parts = []
                for item, _case, dataset in pair:
                    times, known = data.output_times(item, dataset)
                    unit = " s" if known else ""
                    parts.append(
                        f"{item.name}: {dataset.label}, {len(times)} outputs, "
                        f"{times[0]:.4g}–{times[-1]:.4g}{unit}"
                    )
                text = "\n".join(parts)
            except (OSError, ValueError) as error:
                text = str(error)
        self.note.setText(text)
        ok.setEnabled(fine)

    def options(self) -> dict:
        whole = self.over.currentData() == OVER[1]
        first = self.source.currentIndex() <= 0
        return {
            "run": self.cases[0].currentData() or "",
            "reference": self.cases[1].currentData() or "",
            "source": "" if first else str(self.source.currentData()),
            "over": self.over.currentData(),
            "reference_shift": float(self.shift.value()),
            **(
                {"start": float(self.start.value()), "end": float(self.end.value())}
                if whole
                else {}
            ),
        }
